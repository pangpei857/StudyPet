from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from study_pet.activity_sensing import (ActivitySample, ActivitySummary, DesktopActivityTracker,
                                        meeting_window, microphone_in_use)
from study_pet.care_strategy import InnerThought, InnerThoughtQueue
from study_pet.chat_store import ChatStore
from study_pet.research_logger import ResearchLogger
from study_pet.state_estimator import MultimodalStateEstimator
from study_pet.support_memory import SupportMemory
from study_pet.vision_behavior import VisualCueSnapshot


class TimingTests(unittest.TestCase):
    def test_meetings_and_safe_probe(self):
        for name in ('wemeetapp.exe', 'ZOOM.exe', 'teams.exe', 'ms-teams.exe'):
            self.assertTrue(meeting_window(name))
        for name in ('Feishu.exe', 'lark.exe', 'dingtalk.exe', 'wechat', 'qq'):
            self.assertTrue(meeting_window(name, '语音通话'))
            self.assertFalse(meeting_window(name, '群聊'))
        self.assertFalse(microphone_in_use(lambda: 1/0))
        self.assertTrue(microphone_in_use(lambda: True))

    def test_breakpoint_windows_and_reset(self):
        tracker = DesktopActivityTracker()
        for i in range(13):
            tracker.update(ActivitySample(i, 'study', 'a', 0))
        for idle in range(1, 17):
            act = tracker.update(ActivitySample(12+idle, 'study', 'a', idle))
            self.assertEqual(act.breakpoint_kind, 'typing_pause' if 4 <= idle <= 15 else '')
            self.assertEqual(act.deep_thinking, idle >= 8)
        tracker.update(ActivitySample(29, 'study', 'b', 0))
        self.assertEqual(tracker.update(ActivitySample(32, 'study', 'b', 3)).breakpoint_kind, 'window_switch')
        self.assertFalse(tracker.update(ActivitySample(90, 'study', 'b', 4)).natural_breakpoint)
        tracker.update(ActivitySample(91, 'entertainment', 'c'))
        self.assertFalse(tracker.update(ActivitySample(92, 'study', 'b', 10)).deep_thinking)

    def test_stagnation_never_confirms_and_smile_cancels(self):
        estimator = MultimodalStateEstimator()
        for t in range(30):
            act = ActivitySummary(t, 'study', 120, study_stagnation_seconds=120, deep_thinking=t>10)
            state = estimator.evaluate(t, focus_active=True, activity=act)
            self.assertLess(state.confused_level, 2)
            self.assertIsNone(state.feedback_event)
        vis = VisualCueSnapshot(30, valid_face=True, expression_seconds=6, hand_face_seconds=6)
        self.assertEqual(estimator.evaluate(30, focus_active=True, activity=act, visual=vis,
                                           smile_or_laugh_recent=True).confused_level, 0)

    def test_silent_outcome_consumes_episode_but_not_global_cooldown(self):
        estimator = MultimodalStateEstimator()
        for t in range(4):
            vis = VisualCueSnapshot(t, valid_face=True, expression_score=.65,
                                    expression_seconds=6, hand_face_seconds=6)
            event = estimator.evaluate(t, focus_active=True, visual=vis).feedback_event
            if event:
                break
        self.assertIsNotNone(event)
        estimator.acknowledge_delivery(event, False, t, handled=True)
        self.assertEqual(estimator.cooldown_remaining(t, 'distracted'), 0)
        self.assertIsNone(estimator.evaluate(t+1, focus_active=True, visual=vis).feedback_event)
        estimator.acknowledge_delivery(event, True, t+2)
        self.assertGreater(estimator.cooldown_remaining(t+2, 'distracted'), 0)

    def test_meeting_queue_merges_expires_and_releases(self):
        q = InnerThoughtQueue()
        act = ActivitySummary(1, in_meeting=True, natural_breakpoint=True)
        q.enqueue(InnerThought('care', 1))
        q.enqueue(InnerThought('care', 4, 2))
        q.enqueue(InnerThought('phone', 2))
        self.assertEqual(len(q.pending), 2)
        self.assertIsNone(q.poll(5, act)[0])
        self.assertEqual(q.poll(9, replace(act, in_meeting=False))[0].created_at, 1)
        self.assertEqual(q.poll(62, act)[1][0].kind, 'phone')
        q.enqueue(InnerThought('care', 80))
        typing = replace(act, actively_typing=True)
        q.poll(81, typing)
        self.assertEqual(q.poll(96, typing)[1][0].kind, 'care')

    def test_ignore_downgrade_and_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            mem = SupportMemory(folder)
            mem.set_enabled(True)
            for tier in ('bubble', 'ambient_only', 'extended_cooldown'):
                self.assertTrue(mem.record_feedback(uuid4().hex, uuid4().hex, 'care', 'mixed', 'ignored_timeout'))
                pref = mem.preferences('mixed')['care']
                self.assertEqual(pref.delivery_tier, tier)
            self.assertEqual(pref.cooldown_multiplier, 2)
            mem.restore('mixed', 'care')
            self.assertFalse(mem.preferences('mixed'))
            self.assertEqual(len(mem.recent()), 3)
            self.assertTrue(mem.record_feedback(uuid4().hex, uuid4().hex, 'care', 'mixed', 'ignored_timeout'))
            self.assertEqual(mem.preferences('mixed')['care'].delivery_tier, 'bubble')

    def test_log_whitelist_rotation_export_and_clear(self):
        with tempfile.TemporaryDirectory() as folder:
            log = ResearchLogger(folder, max_bytes=600)
            self.assertFalse(log.log('care'))
            self.assertFalse(log.path.exists())
            log.enabled = True
            for _ in range(3):
                self.assertTrue(log.log('confused', session_id='PRIVATE', feedback='PRIVATE',
                    context_features={'title':'PRIVATE', 'activity_cat':'PRIVATE', 'visual_score':'PRIVATE',
                                      'in_meeting':True, 'audio':'PRIVATE'}, action_level='A2'))
            output = Path(folder)/'export.jsonl'
            log.export(output)
            data = output.read_text()
            self.assertNotIn('PRIVATE', data)
            self.assertNotIn('title', data)
            self.assertEqual(len(data.splitlines()), 2)
            self.assertTrue(json.loads(data.splitlines()[0])['context_features']['in_meeting'])
            log.clear()
            self.assertFalse(log.path.exists() or log.backup.exists())

    def test_legacy_chat_text_not_copied_into_learning_memory(self):
        from study_pet.long_term_memory import LongTermMemory
        with tempfile.TemporaryDirectory() as folder:
            memory = LongTermMemory(folder)
            memory.consolidate_session({'scope': 'session', 'target': 's1',
                'tasks': [{'task':'学习'}], 'study_seconds': 120,
                'chats': [{'id':'t1', 'status':'complete', 'question':'PRIVATE chat'}]})
            self.assertTrue(memory.items('episode'))
            self.assertNotIn('PRIVATE', str(memory.items('episode')))

    def test_first_poll_after_long_typing_discards_old_intent(self):
        queue = InnerThoughtQueue()
        queue.enqueue(InnerThought('phone', 0))
        queue.enqueue(InnerThought('care', 14))
        act = ActivitySummary(17, actively_typing=True, typing_burst_seconds=16)
        self.assertEqual([x.kind for x in queue.poll(17, act)[1]], ['phone'])
        self.assertIn('care', queue.pending)

    def test_new_turn_text_never_reaches_database(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ChatStore(folder)
            conversation = store.new_conversation('PRIVATE title')
            identifier = store.start_turn(conversation, 'PRIVATE chat', 'chat', 'test')
            store.update_turn(identifier, 'PRIVATE answer', 'complete')
            self.assertEqual(store.turns(conversation)[0]['answer'], 'PRIVATE answer')
            self.assertNotIn(b'PRIVATE', store.path.read_bytes())

"""Counterexamples and causal replays for local intervention timing."""
import json
from datetime import timedelta
from unittest.mock import patch
import unittest

from tests import test_companion_features as features
from tests import test_coach_ui as camera_fixture
from study_pet.activity_sensing import ActivitySample, ActivitySummary, DesktopActivityTracker
from study_pet.care_strategy import InnerThought, InnerThoughtQueue
from study_pet.perception import FeedbackEvent
from study_pet.state_estimator import MultimodalStateEstimator
from study_pet.support_policy import Experience, decide, moment_for
from study_pet.vision_behavior import VisualCueSnapshot


def completed_pauses(durations, *, censor=False):
    tracker = DesktopActivityTracker()
    time = 100.

    def update(idle):
        nonlocal time
        time += 1.
        return tracker.update(ActivitySample(time, 'study', 'redacted', idle))

    for length in durations:
        for _ in range(15):
            update(0)
        for idle in range(1, length+1):
            update(idle)
        if censor:
            tracker.rhythm.censor()
        update(0)
    for _ in range(15):
        update(0)
    return [update(i) for i in range(1, 8)]


class PolicyTests(unittest.TestCase):
    def test_resume_recording_never_backfills_an_unlogged_episode(self):
        estimator = MultimodalStateEstimator()
        def step(t, recording):
            return estimator.evaluate(t, focus_active=True, record_behaviors=recording,
                activity=ActivitySummary(t, category='entertainment', entertainment_seconds=45))
        for t in range(8):
            self.assertFalse(step(t, False).behavior_events)
        old = estimator.active_episode('distracted', 7)
        self.assertTrue(old)
        self.assertFalse(step(8, True).behavior_events)
        self.assertFalse(step(9, True).behavior_events)
        row, = step(10, True).behavior_events
        self.assertNotEqual(row['id'],old)
        self.assertEqual(row['duration'],2.)
        closed, = step(11, False).behavior_events
        self.assertEqual((closed['status'],closed['duration']), ('closed',2.))
        self.assertFalse(step(12, False).behavior_events)

    def test_same_pause_different_personal_rhythm_and_no_lookahead(self):
        short = completed_pauses([4] * 6)
        long = completed_pauses([9] * 6)
        cold = completed_pauses([])
        excluded = completed_pauses([4] * 6, censor=True)
        for samples in (short, long, cold, excluded):
            self.assertEqual(moment_for(samples[3]), 'typing_pause')
        self.assertEqual(long[3].pause_survival, 1.)
        self.assertEqual(excluded[3].pause_survival, 1.)
        self.assertEqual(cold[3].pause_survival, 1.)
        self.assertAlmostEqual(short[3].pause_survival, .4)
        self.assertEqual(short[4].pause_survival, 1.)
        self.assertEqual(decide('care', 'typing_pause', pause_survival=.4).reason, 'short_pause')
        self.assertEqual(decide('care', 'typing_pause', pause_survival=1.).action, 'speak')

    def test_positive_history_never_buys_a_busy_moment(self):
        for moment in ('flow', 'occupied', 'meeting', 'thinking', 'reference', 'unknown'):
            with self.subTest(moment=moment):
                d = decide('confused', moment, evidence=1., cues=3, history=Experience(accepted=500))
                self.assertEqual(d.action, 'wait')
        self.assertEqual(moment_for(ActivitySummary(1., in_meeting=True, natural_breakpoint=True)), 'meeting')
        self.assertEqual(moment_for(ActivitySummary(1., input_paused=False, natural_breakpoint=True)), 'flow')
        self.assertEqual(moment_for(ActivitySummary(1., category='study', ping_pong_count_60s=4)), 'reference')
        self.assertEqual(decide('confused', 'thinking', evidence=.95, cues=2, mode='supportive').action, 'wait')

    def test_separate_evidence_and_opportunity(self):
        initial = decide('care', 'pause')
        corrected = decide('care', 'pause', history=Experience(corrected=3))
        delayed = decide('care', 'pause', history=Experience(delayed=3))
        self.assertEqual(initial.action, 'speak')
        self.assertEqual(corrected.opportunity, initial.opportunity)
        self.assertEqual(delayed.need, initial.need)
        self.assertEqual((corrected.action, delayed.action), ('ambient', 'wait'))
        self.assertEqual(decide('care', 'pause', load=1.).action, 'wait')
        self.assertEqual(decide('care', 'pause', remaining=10).action, 'silent')
        self.assertEqual(decide('care', 'pause', remaining=60).strategy, 'check')
        self.assertEqual(decide('break_due', 'pause', load=1.).action, 'speak')
        self.assertEqual(decide('confused', 'pause', tier='off', history=Experience(accepted=999)).action, 'silent')

    def test_timing_feedback_adjusts_only_the_available_margin(self):
        earlier = Experience(late=1)
        later = Experience(early=1)
        neutral = Experience(early=1, late=1)
        default = decide('care', 'typing_pause')
        wait = decide('care', 'typing_pause', history=later, available_for=1.99)
        self.assertEqual((wait.action, wait.reason, wait.need), ('wait','prefer_later',default.need))
        self.assertEqual(decide('care','typing_pause',history=later,available_for=2).action, 'speak')
        self.assertEqual(decide('care','typing_pause',history=neutral).action, 'speak')
        self.assertEqual(decide('care','typing_pause',pause_survival=.4).action, 'wait')
        self.assertEqual(decide('care','typing_pause',history=earlier,pause_survival=.4).action, 'speak')
        self.assertEqual(decide('care','thinking',history=earlier).action, 'wait')
        self.assertEqual(decide('care','flow',history=earlier).action, 'wait')
        self.assertEqual(decide('break_due','typing_pause',history=later).action, 'speak')
        self.assertLess(Experience(early=1,right=2).timing_bias, later.timing_bias)

    def test_repeated_frame_cannot_renew_or_change_episodes(self):
        queue = InnerThoughtQueue()
        first = queue.enqueue(InnerThought('phone', 10., episode_id='a'))
        later = queue.enqueue(InnerThought('phone', 62., episode_id='a'))
        self.assertEqual(first.candidate_id, later.candidate_id)
        self.assertEqual(later.created_at, 10.)
        item, expired = queue.poll(70., ActivitySummary(70., input_paused=True, idle_seconds=6))
        self.assertIsNone(item)
        self.assertEqual(len(expired), 1)
        new = queue.enqueue(InnerThought('phone', 71., episode_id='b'))
        self.assertNotEqual(first.candidate_id, new.candidate_id)


class DeliveryTests(unittest.TestCase):
    setUp = features.CompanionFeaturesTests.setUp
    tearDown = features.CompanionFeaturesTests.tearDown
    advance = features.CompanionFeaturesTests.advance
    simulated_camera = camera_fixture.CoachUiTests.simulated_camera
    feed_phone = camera_fixture.CoachUiTests.feed_phone

    def logs(self):
        return [json.loads(line) for line in self.c.research.path.read_text(encoding='utf8').splitlines()]

    def test_phone_is_put_down_while_queued_even_if_recording_off(self):
        c = self.c
        sample = dict(idle_seconds=.25)
        c.activity_sampler = lambda ts: ActivitySample(ts, 'study', 'book', **sample)
        c.set_activity_sensing(True)
        c.set_research(True)
        c.begin()
        camera = self.simulated_camera()
        camera.record.setChecked(False)
        self.feed_phone(camera, 5)
        item = c.thoughts.pending['phone']
        self.assertIsNotNone(item.episode_id)
        self.assertIsNone(item.event.behavior_id)
        self.feed_phone(camera, 1, False)
        sample['idle_seconds'] = 5
        self.feed_phone(camera, 2, False)
        self.assertFalse(c.thoughts.pending)
        self.assertFalse(c.history.reminders())
        logs = [row for row in self.logs() if row['candidate_id'] == item.candidate_id]
        self.assertEqual([row['decision']['queued'] for row in logs], [True, False])
        self.assertEqual(logs[-1]['decision']['dropped_reason'], 'recovered')
        self.assertNotIn(item.episode_id, json.dumps(logs))

    def test_continuing_phone_after_pause_causes_one_delayed_bubble(self):
        c = self.c
        sample = dict(idle_seconds=.25)
        c.activity_sampler = lambda ts: ActivitySample(ts, 'study', 'book', **sample)
        c.set_activity_sensing(True)
        c.set_research(True)
        c.begin()
        camera = self.simulated_camera()
        self.feed_phone(camera, 5)
        item = c.thoughts.pending['phone']
        sample['idle_seconds'] = 5
        self.feed_phone(camera, 5)
        self.assertEqual(len(c.history.reminders()), 1)
        rows = [r for r in self.logs() if r['candidate_id'] == item.candidate_id]
        self.assertEqual([r['decision']['action_level'] for r in rows], ['A0', 'A2'])
        self.assertGreater(rows[-1]['decision']['deferred_wait_s'], 0)

    def test_return_to_task_cancels_even_with_entertainment_grace_period(self):
        c = self.c
        c.state_estimator.settings.record_behaviors = False
        c.set_research(True)
        current = dict(category='entertainment', window_token='film', idle_seconds=.5)
        c.activity_sampler = lambda ts: ActivitySample(ts, **current)
        c.set_activity_sensing(True)
        c.begin()
        self.advance(23)
        self.assertTrue(c.thoughts.pending['distracted'].episode_id)
        current.update(category='study', window_token='doc', idle_seconds=5.)
        self.advance()
        self.assertGreater(c.activity_now().entertainment_seconds, 0)
        self.assertFalse(c.thoughts.pending)
        self.assertFalse(c.history.reminders())
        self.assertEqual(self.logs()[-1]['decision']['dropped_reason'], 'recovered')

    def test_end_quiet_and_positive_cue_cancel_instead_of_replaying(self):
        c = self.c
        c.set_research(True)
        c.begin()
        c.activity_enabled = True
        c.activity_tracker.latest = ActivitySummary(self.now, actively_typing=True)
        event = FeedbackEvent('care', 'private details', 'care')
        c.route_vision_event(event)
        c.receive_visual_cues(VisualCueSnapshot(self.now, valid_face=True, smile_score=.8, smile_seconds=.7))
        c.drain_thoughts()
        self.assertFalse(c.thoughts.pending)
        self.assertEqual(self.logs()[-1]['decision']['dropped_reason'], 'positive_cue')
        c.route_vision_event(FeedbackEvent('phone', 'private details', 'care'))
        c.toggle_care_snooze()
        self.assertFalse(c.thoughts.pending)
        c.toggle_care_snooze()
        c.route_vision_event(FeedbackEvent('phone', 'private details', 'care'))
        c.drain_thoughts(round_end=True)
        self.assertFalse(c.thoughts.pending)
        self.assertFalse(c.history.reminders())
        self.assertEqual(self.logs()[-1]['decision']['dropped_reason'], 'round_end')
        self.assertNotIn('private', c.research.path.read_text(encoding='utf8'))

    def test_expired_break_is_rearmed_and_user_postponement_wins(self):
        c = self.c
        sample = dict(idle_seconds=.2)
        c.activity_sampler = lambda ts: ActivitySample(ts, 'study', 'book', **sample)
        c.set_activity_sensing(True)
        c.coach.configure(interval_minutes=1)
        c.begin()
        self.advance(61)
        self.assertIn('break_due', c.thoughts.pending)
        self.advance(89)
        self.assertNotIn('break_due', c.thoughts.pending)
        self.advance(2)
        self.assertIn('break_due', c.thoughts.pending)
        self.assertFalse(c.history.reminders())
        sample['idle_seconds'] = 5
        self.advance()
        event, = c.history.reminders()
        self.assertEqual(event['kind'], 'break_due')
        self.assertTrue(c.respond_to_reminder(event['id'], 'later'))
        self.advance(35)
        self.assertEqual(len(c.history.reminders()), 1)

    def test_simultaneous_candidates_compete_for_one_opening(self):
        c = self.c
        c.coach.configure(global_cooldown_seconds=0, kind_cooldown_seconds=0)
        c.begin()
        c.activity_enabled = True
        c.activity_tracker.latest = ActivitySummary(self.now, actively_typing=True)
        for kind in ('care', 'phone'):
            c.route_vision_event(FeedbackEvent(kind, 'deferred', 'care'))
        self.assertEqual(len(c.thoughts.pending), 2)
        self.now += 4
        c.activity_tracker.latest = ActivitySummary(self.now, category='study', natural_breakpoint=True)
        c.drain_thoughts()
        c.drain_thoughts()
        self.assertEqual([r['kind'] for r in c.history.reminders()], ['phone'])
        self.assertFalse(c.thoughts.pending)

    def test_pending_break_gets_priority_at_the_same_pause_as_new_signal(self):
        c = self.c
        c.coach.configure(interval_minutes=1, global_cooldown_seconds=0, kind_cooldown_seconds=0)
        c.begin()
        c.activity_enabled = True
        c.activity_tracker.latest = ActivitySummary(self.now, actively_typing=True)
        c.coach.streak_seconds=60
        c.update_coach()
        self.assertIn('break_due', c.thoughts.pending)
        self.now += 4
        c.activity_tracker.latest = ActivitySummary(self.now, category='neutral', idle_seconds=5.)
        c.route_vision_event(FeedbackEvent('care','candidate','care'))
        c.drain_thoughts()
        self.assertEqual([r['kind'] for r in c.history.reminders()], ['break_due'])

    def test_new_and_queued_candidates_obey_the_same_post_chat_window(self):
        c = self.c
        c.begin()
        c._last_chat_sent_at = self.now
        c._last_chat_session_id = c.session.round_id
        self.advance(31)
        self.assertTrue(c.route_vision_event(FeedbackEvent('care','candidate','care')))

    def test_same_idle_is_not_a_confusion_claim_and_badge_is_voluntary(self):
        c = self.c
        c.panel.task.setText('精读实验论文')
        c.activity_sampler = lambda ts: ActivitySample(ts, 'study', 'book', 50)
        c.set_activity_sensing(True)
        c.begin()
        self.advance(120)
        self.assertFalse(c.history.reminders())
        self.assertEqual(c.ambient_cue, 'thinking_cue')
        with patch('study_pet.chat_network.ChatClient.start') as send:
            c.pet.badge.click()
            self.assertIn('证据', c.chat_panel.support_card.step.text())
            self.assertFalse(c.chat_panel.chats.conversations())
            send.assert_not_called()
        self.assertFalse(c.memory.recent())

    def test_memory_downweights_delays_only_at_matching_time_then_fades(self):
        c = self.c
        c.memory.set_enabled(True)
        c.begin()
        c.set_care_mode('balanced')
        c.activity_enabled = True
        c.activity_tracker.latest = ActivitySummary(self.now, category='neutral', idle_seconds=5)
        mode = c.learning_mode()
        for i in range(4):
            self.assertTrue(c.memory.record_feedback(f'{i:032x}', c.session.round_id,
                'care', mode, 'snooze', moment='pause'))
        self.assertEqual(c.assess_support('care')[0].action, 'wait')
        self.assertEqual(c.assess_support('phone')[0].action, 'speak')
        self.assertFalse(c.memory.preferences('paper' if mode != 'paper' else 'computer', moment='pause'))
        c.activity_tracker.latest = ActivitySummary(self.now, category='neutral', idle_seconds=5,
                                                    natural_breakpoint=True)
        self.assertEqual(c.assess_support('care')[0].experience, 0.)
        c.activity_tracker.latest = ActivitySummary(self.now, category='neutral', idle_seconds=5)
        self.wall += timedelta(days=21)
        self.assertAlmostEqual(c.assess_support('care')[0].experience, .5)
        self.assertEqual(c.assess_support('care')[0].action, 'speak')
        c.set_delivery('care', 'bubble')
        self.assertEqual(c.assess_support('care')[0].experience, 0.)
        self.assertEqual(len(c.memory.recent()), 4)

    def test_switching_off_a_signal_cancels_its_waiting_invitation(self):
        c=self.c
        c.begin()
        c.activity_enabled=True
        c.activity_tracker.latest=ActivitySummary(self.now, category='study',actively_typing=True)
        c.route_vision_event(FeedbackEvent('phone','...', 'care'))
        self.assertIn('phone', c.thoughts.pending)
        original = c.state_estimator.settings.as_dict()
        c.on_vision_settings(dict(original,phone_enabled=False))
        self.assertNotIn('phone', c.thoughts.pending)
        c.on_vision_settings(original)
        c.activity_tracker.latest=ActivitySummary(self.now, category='study',idle_seconds=5, natural_breakpoint=True)
        c.drain_thoughts()
        self.assertFalse(c.history.reminders())


if __name__ == '__main__':
    unittest.main()

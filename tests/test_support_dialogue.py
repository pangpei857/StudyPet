"""Support should be optional, task-aware, responsive to corrections, and local."""
from contextlib import closing
import json
import sqlite3
import unittest
from datetime import timedelta
from unittest.mock import patch

from tests import test_companion_features as features
from study_pet.activity_sensing import ActivitySummary
from study_pet.chat_core import build_messages
from study_pet.perception import FeedbackEvent
from study_pet.support_dialogue import (card_text, draft, intent, pause_request,
                                        recent_questions, support_reply, topic_for)


class DialogueTests(unittest.TestCase):
    def test_scaffolds_are_task_specific_and_detail_can_override_current_task(self):
        for goal, expected in (('精读论文', '证据'), ('写论文初稿', '读者'), ('调试代码', '预期'),
                               ('做汇报PPT', '标题'), ('复习单词', '遮住'), ('证明定理', '条件'),
                               ('设计实验', '比较'), ('刷题', '求什么')):
            with self.subTest(goal=goal):
                self.assertIn(expected, card_text('hint', goal))
                self.assertNotEqual(card_text('hint', goal), card_text('check', goal))
        self.assertEqual(topic_for('我的程序编译报错', '阅读论文'), 'code')
        self.assertIn('下标', support_reply('IndexError: list index out of range', '论文'))
        self.assertIn('最小输入', support_reply(draft('hint', '调试代码'), '调试代码'))

    def test_controls_require_a_direct_request(self):
        for text in ('别再提醒我怎么做这题', '“先别打扰我”怎么翻译', '我不是在查资料',
                     '我在查资料时怎么做笔记', '如果我自己想想，会不会更好？', '我刚才在写算法'):
            self.assertEqual(pause_request(text), '', text)
        self.assertEqual(pause_request('请先不要打扰我。'), 'snooze')
        self.assertEqual(pause_request('我正在查资料'), 'research')
        self.assertEqual(pause_request('让我自己想想。'), 'thinking')
        self.assertEqual(pause_request('谢谢，我现在不需要帮助。'), 'thinking')
        self.assertEqual(pause_request('我想先自己来'), 'thinking')
        self.assertFalse(pause_request('我不需要提示，直接讲完整答案'))
        self.assertFalse(pause_request('我想自己来写引言，给我一点建议'))

    def test_listening_does_not_validate_self_blame_or_force_a_lesson(self):
        self.assertEqual(intent('我真没用'), 'listen')
        self.assertEqual(intent('不是不想听建议，可以讲解这道题吗'), 'explain')
        for text in ('好累，先别给我建议', '我只想吐槽', '好难，想聊聊'):
            self.assertIn('听', support_reply(text))
            self.assertNotIn('ACTION', support_reply(text))
        self.assertIn('能力', support_reply('被问住了，感觉自己很笨'))
        self.assertNotIn('？', support_reply('谢谢，我搞懂了'))
        self.assertIn('暂时合上', support_reply('换个方法', recent=['看论文卡住了']))

    def test_does_not_use_turns_from_other_rounds_or_resume_a_finished_problem(self):
        turn = dict(session_id='A', status='complete', purpose='chat', user_text='看论文卡住了')
        self.assertFalse(recent_questions([turn], 'B'))
        self.assertFalse(recent_questions([turn, dict(turn, user_text='搞懂了')], 'A'))
        self.assertFalse(recent_questions([turn, dict(turn, purpose='plan')], 'A'))
        self.assertTrue(recent_questions([turn], 'A'))

    def test_model_gets_selected_guidance_without_embedding_input_in_system(self):
        text = 'PRIVATE-TEXT 这次只想吐槽，别给建议'
        system = build_messages([], text)[0]['content']
        self.assertIn('先倾听', system)
        self.assertNotIn('PRIVATE-TEXT', system)
        self.assertNotIn('先倾听', build_messages([], text, purpose='plan')[0]['content'])
        self.assertIn('自检问题', build_messages([], '我想自检一下')[0]['content'])


class SupportInteractionTests(unittest.TestCase):
    setUp = features.CompanionFeaturesTests.setUp
    tearDown = features.CompanionFeaturesTests.tearDown
    advance = features.CompanionFeaturesTests.advance

    def open_invitation(self):
        c = self.c
        c.panel.task.setText('精读论文 Private-Task')
        c.begin()
        c.activity_enabled = True
        c.activity_tracker.latest = ActivitySummary(self.now, category='study', idle_seconds=5.,
                                                    natural_breakpoint=True, breakpoint_kind='typing_pause')
        return c.route_vision_event(FeedbackEvent('care', 'PRIVATE message', 'care'))

    def test_explicit_outcomes_change_the_next_invitation_only_in_context(self):
        c = self.c
        c.memory.set_enabled(True)
        c.set_research(True)
        c.select_privacy('rules')
        c.coach.configure(global_cooldown_seconds=0, kind_cooldown_seconds=0)
        event = self.open_invitation()
        with patch('study_pet.chat_network.ChatClient.start') as send:
            c.pet.bubble.action_buttons['help'].click()
            panel = c.chat_panel
            card = panel.support_card
            self.assertTrue(card.isVisible())
            self.assertIn('证据', card.step.text())
            self.assertFalse(c.memory.recent()[0].ratings)
            card.alternate.click()
            self.assertEqual(card.method, 'check')
            self.assertIn('自检', panel.composer.toPlainText())
            card.useful.click()
            self.assertTrue(card.isHidden())
            self.assertFalse(panel.composer.toPlainText())
            self.assertFalse(panel.chats.conversations())
            send.assert_not_called()
        record, = c.memory.recent()
        self.assertEqual(record.ratings, {'hint': 'unhelpful', 'check': 'helpful'})
        self.assertEqual(record.moment, 'typing_pause')
        c.panel.hide()
        self.assertEqual(c.assess_support('care')[0].strategy, 'check')
        c.activity_tracker.latest = ActivitySummary(self.now, category='neutral', idle_seconds=5)
        self.assertEqual(c.assess_support('care')[0].strategy, 'hint')
        rows = [json.loads(s) for s in c.research.path.read_text(encoding='utf8').splitlines()]
        rows = [r for r in rows if r['event_id']==event]
        self.assertEqual([r['stage'] for r in rows], ['decision', 'feedback', 'outcome', 'outcome'])
        self.assertEqual([r['context_features']['strategy'] for r in rows], ['hint','hint','hint','check'])
        self.assertEqual(len({r['candidate_id'] for r in rows}), 1)
        self.assertEqual(len(rows[0]['candidate_id']), 32)
        self.assertNotIn('private', json.dumps(rows).lower())
        c.activity_enabled = False
        c.stop()
        self.assertTrue(self.open_invitation())
        self.assertIn('自检', c.pet.bubble.action_buttons['help'].text())
        self.assertIn('检查', c.pet.bubble.raw_text)
        c.memory.set_enabled(False)
        self.assertEqual(c.assess_support('care')[0].strategy, 'hint')

    def test_edited_drafts_survive_open_change_and_close(self):
        c = self.c
        key = self.open_invitation()
        panel = c.ensure_chat_panel()
        panel.composer.setPlainText('这份草稿不能覆盖')
        self.assertTrue(c.respond_to_reminder(key, 'talk'))
        self.assertEqual(panel.support_card.method, 'listen')
        panel.support_card.listen.click()
        panel.support_card.alternate.click()
        panel.support_card.dismiss.click()
        self.assertEqual(panel.composer.toPlainText(), '这份草稿不能覆盖')
        self.assertFalse(c.memory.path.exists())
        self.assertFalse(c.research.path.exists())
        self.assertFalse(panel.chats.conversations())

    def test_refocus_is_opt_in_and_leaves_the_timer_and_goal_intact(self):
        c = self.c
        c.begin()
        key = c.route_vision_event(FeedbackEvent('phone', '...', 'remind'))
        original = (c.session.round_id, c.session.task, c.session.remaining)
        self.assertTrue(c.respond_to_reminder(key, 'refocus'))
        self.assertEqual(c.chat_panel.support_card.method, 'refocus')
        self.assertEqual(original, (c.session.round_id, c.session.task, c.session.remaining))
        self.assertFalse(c.respond_to_reminder(key, 'talk'))

    def test_example_can_show_a_step_without_training_or_starting_devices(self):
        c = self.c
        c.memory.set_enabled(True)
        c.set_research(True)
        c.panel.task.setText('阅读 PRIVATE 论文')
        sample = c.send_sample('confused')
        self.assertTrue(c.respond_to_reminder(sample, 'help'))
        p = c.chat_panel
        self.assertIn('主张', p.support_card.step.text())
        self.assertIn('PRIVATE', p.composer.toPlainText())
        p.context_check.setChecked(False)
        self.assertNotIn('PRIVATE', p.composer.toPlainText())
        p.support_card.alternate.click()
        p.support_card.useful.click()
        self.assertFalse(c.memory.recent())
        self.assertFalse(c.research.path.exists())
        self.assertFalse(p.chats.conversations())
        self.assertIsNone(c.vision_controller)
        self.assertIsNone(c.audio_sensing)

    def test_offline_turns_can_listen_switch_topic_and_end(self):
        c = self.c
        c.panel.task.setText('读论文')
        c.select_privacy('rules')
        c.begin()
        p = c.ensure_chat_panel()

        def ask(text):
            self.assertTrue(p.send_text(text))
            return p._turns[-1]['answer']

        self.assertIn('听', ask('我只想吐槽，先别给我建议'))
        self.assertIn('能力', ask('被问住了，感觉自己很笨'))
        self.assertIn('证据', ask('现在给我个提示'))
        self.assertIn('合上', ask('换个思路'))
        self.assertIn('下标', ask('Python 报错 IndexError'))
        self.assertNotIn('？', ask('谢谢，我懂了'))
        self.assertNotIn('合上', ask('换个方法，调试代码'))
        self.assertNotIn('ACTION', ask('我很累，只想说说'))

    def test_pause_commands_take_effect_locally_even_with_model_ready(self):
        c = self.c
        c.select_privacy('ollama')
        c.begin()
        panel = c.ensure_chat_panel()
        with patch.object(panel.client, 'start') as send:
            self.assertTrue(panel.send_text('我在查资料'))
            self.assertTrue(c.reminder_gate.phone_paused and c.reminder_gate.distracted_paused)
            self.assertFalse(c.reminder_gate.care_paused)
            self.assertTrue(panel.send_text('我先自己想想'))
            self.assertTrue(c.reminder_gate.sigh_paused and c.reminder_gate.confused_paused)
            self.assertTrue(panel.send_text('先别打扰我'))
            self.assertTrue(c.reminder_gate.snoozed)
            send.assert_not_called()
        self.now += 601
        self.assertFalse(c.reminder_gate.snoozed)

    def test_cloud_quick_chat_never_attaches_sensor_or_preference_data(self):
        c = self.c
        c.select_privacy('deepseek')
        c.begin()
        c.implicit_cues.observe('smile', self.now)
        panel = c.ensure_chat_panel()
        panel.memory_context=lambda:'PRIVATE-MEMORY'
        with patch.object(panel.vault,'load',return_value='test'), patch.object(panel.client,'start') as send:
            self.assertTrue(panel.send_text('我想吐槽',from_quick=True))
        messages=send.call_args.args[2]
        self.assertEqual(len(messages),2)
        self.assertIn('先倾听',messages[0]['content'])
        self.assertNotIn('微笑约',str(messages))
        self.assertNotIn('PRIVATE-MEMORY',str(messages))

    def test_listen_selection_survives_replacing_the_draft_and_expires_on_a_new_round(self):
        c = self.c
        c.select_privacy('rules')
        key = self.open_invitation()
        c.respond_to_reminder(key,'talk')
        panel = c.chat_panel
        panel.composer.setPlainText('今天组会又被同一个问题问住了')
        self.assertTrue(panel.send())
        self.assertIn('听', panel._turns[-1]['answer'])
        self.assertEqual(panel.active_support_method(), 'listen')
        self.assertTrue(panel.send_text('我还没整理好思路'))
        self.assertIn('听', panel._turns[-1]['answer'])
        self.assertTrue(panel.send_text('可以给我一点提示吗'))
        self.assertIn('证据', panel._turns[-1]['answer'])
        self.assertEqual(panel.active_support_method(), '')
        self.assertTrue(panel.send_text('我只想吐槽'))
        self.assertEqual(panel.active_support_method(), 'listen')
        c.activity_enabled = False
        c.stop()
        c.begin()
        self.assertEqual(panel.active_support_method(), '')

    def test_hover_and_late_feedback_keep_original_context_without_an_ignore(self):
        c = self.c
        c.memory.set_enabled(True)
        c.set_research(True)
        key = self.open_invitation()
        c.pet.bubble.hovering = True
        self.now += 61
        self.wall += timedelta(seconds=61)
        c.check_feedback()
        self.assertFalse(c.memory.recent())
        self.assertFalse(c._followups)
        self.assertTrue(c.respond_to_reminder(key, 'talk'))
        record, = c.memory.recent()
        self.assertEqual((record.moment, record.strategy), ('typing_pause', 'listen'))
        rows = [json.loads(line) for line in c.research.path.read_text(encoding='utf8').splitlines()]
        self.assertEqual([r['stage'] for r in rows], ['decision','followup','feedback'])
        self.assertEqual(len({r['candidate_id'] for r in rows}), 1)

    def test_no_retroactive_timeout_or_outcome_when_disabling_memory(self):
        c = self.c
        c.memory.set_enabled(True)
        c.show_companion_settings()
        key = self.open_invitation()
        self.assertTrue(c.respond_to_reminder(key, 'help'))
        c.companion_settings.remember.setChecked(False)
        c.companion_settings.remember.setChecked(True)
        c.chat_panel.support_card.useful.click()
        self.assertFalse(c.memory.recent()[0].ratings)
        c.panel.hide()
        c.activity_enabled = False
        second = c.receive_vision_event(FeedbackEvent('phone','...','care'))
        c.companion_settings.remember.setChecked(False)
        c.companion_settings.remember.setChecked(True)
        self.advance(21)
        self.assertNotIn(second, {r.reminder_id for r in c.memory.recent()})

    def test_overwritten_bubble_is_not_student_feedback(self):
        c = self.c
        c.memory.set_enabled(True)
        c.begin()
        c.receive_vision_event(FeedbackEvent('phone', '...', 'care'))
        c.pet.say('系统完成了另一项操作')
        self.advance(21)
        self.assertFalse(c.memory.recent())

    def test_late_followup_keeps_first_chat_and_never_samples_next_round(self):
        c = self.c
        c.set_research(True)
        key = self.open_invitation()
        original = c.session.round_id
        self.now += 7
        c.note_chat_sent()
        c.activity_enabled = False
        c.stop()
        c.begin()
        c.note_chat_sent()
        self.now += 70
        c.check_feedback()
        rows = [json.loads(s) for s in c.research.path.read_text(encoding='utf8').splitlines()]
        last, = [r for r in rows if r['stage']=='followup' and r['event_id']==key]
        self.assertEqual(last['session_id'],original)
        self.assertTrue(last['feedback']['chatted_60s'])
        self.assertIsNone(last['feedback']['focused_60s'])
        self.assertNotIn('round_elapsed_s',last['context_features'])

    def test_upgrade_old_opt_in_retains_feedback_and_validates_labels(self):
        c = self.c
        c.memory.set_enabled(True)
        with closing(sqlite3.connect(c.memory.path)) as conn, conn:
            ident = 'c' * 32
            stamp = c.memory._stamp(self.wall)
            conn.execute('INSERT INTO feedback VALUES (?,?,?,?,?,?,?,?)',
                         (ident, 'f' * 32, 'care', 'mixed', 'thinking', stamp, stamp, None))
        self.assertAlmostEqual(c.memory.preferences('mixed', moment='pause')['care'].experience.corrected, 1.)
        self.assertFalse(c.memory.record_feedback('a'*32, 'b'*32, 'care', 'mixed', 'help', moment='secret'))
        self.assertTrue(c.memory.record_feedback('a'*32, 'b'*32, 'care', 'mixed', 'help', moment='pause', strategy='hint'))
        self.assertFalse(c.memory.record_outcome('a'*32, 'helpful', expected_response='talk', strategy='hint'))
        self.assertFalse(c.memory.record_outcome('a'*32, 'helpful', strategy='PRIVATE'))
        self.assertTrue(c.memory.record_outcome('a'*32, 'helpful', expected_response='help', strategy='hint'))
        self.assertEqual(len(c.memory.recent()), 2)
        self.assertEqual(c.memory.preferences('mixed', moment='pause')['care'].experience.good, {'hint':1.})
        self.wall += timedelta(days=31)
        self.assertFalse(c.memory.preferences('mixed'))
        self.assertEqual(len(c.memory.recent()), 2)


    def finish_with_review(self):
        c = self.c
        c.panel.hide()
        c.activity_enabled = False
        self.now += 123
        self.wall += timedelta(seconds=123)
        c.stop()
        self.assertIsNotNone(c.session_card)
        return c.session_card

    def test_round_timing_changes_next_gap_without_erasing_what_helped(self):
        c = self.c
        c.memory.set_enabled(True)
        c.set_research(True)
        key = self.open_invitation()
        original = c.session.round_id
        c.pet.bubble.action_buttons['help'].click()
        c.chat_panel.support_card.useful.click()
        card = self.finish_with_review()
        self.assertEqual(card.target, original)
        self.assertTrue(card.timing.isVisible())
        self.assertFalse(card.timing.currentData())
        card.timing.setCurrentIndex(card.timing.findData('early'))
        card.save.click()
        row, = c.memory.recent()
        self.assertEqual((row.response, row.timing, row.ratings), ('help','early',{'hint':'helpful'}))
        logs = [json.loads(s) for s in c.research.path.read_text(encoding='utf8').splitlines()]
        log, = [r for r in logs if r['stage']=='timing']
        self.assertEqual(log['session_id'], original)
        self.assertEqual(log['event_id'], key)
        self.assertEqual(log['feedback']['timing'], 'early')
        self.assertNotIn('private', json.dumps(log).lower())
        self.assertEqual(log['candidate_id'], next(r for r in logs if r['event_id']==key)['candidate_id'])
        c.coach.configure(global_cooldown_seconds=0, kind_cooldown_seconds=0)
        c.begin()
        c.activity_enabled = True
        for elapsed in (0, 1, 2):
            c.activity_tracker.latest = ActivitySummary(self.now, category='study', idle_seconds=4+elapsed,
                                                       natural_breakpoint=True, breakpoint_kind='typing_pause')
            if elapsed == 0:
                self.assertFalse(c.route_vision_event(FeedbackEvent('care', '...', 'care')))
                self.assertEqual(c.last_support_decision.reason, 'prefer_later')
            else:
                c.drain_thoughts()
            self.assertEqual('care' in c.thoughts.pending, elapsed < 2)
            self.now += 1
            self.wall += timedelta(seconds=1)
        self.assertEqual(c.pet.bubble.reminder_kind, 'care')
        self.assertEqual(c.last_support_decision.strategy, 'hint')

    def test_timing_review_can_replace_timeout_without_inventing_acceptance(self):
        c = self.c
        c.memory.set_enabled(True)
        key = self.open_invitation()
        self.now += 21
        self.wall += timedelta(seconds=21)
        c.check_feedback()
        self.assertEqual(c.memory.recent()[0].response, 'ignored_timeout')
        card = self.finish_with_review()
        card.timing.setCurrentIndex(card.timing.findData('late'))
        card.save.click()
        row, = c.memory.recent()
        self.assertEqual((row.response, row.timing), ('timing_only','late'))
        self.assertFalse(c.history.reminder(key)['response'])
        score = c.memory.preferences(row.mode, moment=row.moment)['care']
        self.assertEqual((score.requested_count, score.unanswered_count), (0,0))
        self.assertLess(score.experience.timing_bias, 0.)
        self.assertFalse(c.memory.record_feedback(key, row.session_id, row.kind, row.mode,
                                                'timing_only', moment=row.moment, timing='PRIVATE'))
        self.assertTrue(c.memory.record_feedback(key, row.session_id, row.kind, row.mode,
                                               'timing_only', moment=row.moment, timing='unneeded'))
        self.assertGreater(c.memory.preferences(row.mode)[row.kind].experience.corrected, .9)

    def test_opt_out_and_skip_leave_no_timing_trace(self):
        c = self.c
        self.open_invitation()
        card = self.finish_with_review()
        self.assertTrue(card.timing_row.isHidden())
        card.skip.click()
        c.set_research(True)
        c.coach.configure(global_cooldown_seconds=0, kind_cooldown_seconds=0)
        self.open_invitation()
        card = self.finish_with_review()
        self.assertTrue(card.timing.isVisible())
        card.timing.setCurrentIndex(card.timing.findData('early'))
        card.skip.click()
        self.assertFalse(c.memory.recent())
        self.assertNotIn('"stage":"timing"', c.research.path.read_text(encoding='utf8'))

    def test_changing_consent_cancels_in_flight_round_review(self):
        c = self.c
        c.memory.set_enabled(True)
        c.set_research(True)
        self.open_invitation()
        card = self.finish_with_review()
        card.timing.setCurrentIndex(card.timing.findData('right'))
        c.show_companion_settings()
        c.companion_settings.remember.setChecked(False)
        c.companion_settings.remember.setChecked(True)
        self.assertTrue(card.timing.isVisible())
        c.set_research(False)
        c.set_research(True)
        self.assertTrue(card.timing_row.isHidden())
        card.save.click()
        self.assertFalse(c.memory.recent())
        self.assertNotIn('"stage":"timing"', c.research.path.read_text(encoding='utf8'))

    def test_alternate_method_applies_to_refocus_invitation(self):
        c = self.c
        c.memory.set_enabled(True)
        c.coach.configure(global_cooldown_seconds=0, kind_cooldown_seconds=0)
        c.begin()
        event = FeedbackEvent('phone', '...', 'care')
        key = c.route_vision_event(event)
        self.assertTrue(c.respond_to_reminder(key, 'refocus'))
        c.chat_panel.support_card.alternate.click()
        c.chat_panel.support_card.useful.click()
        c.panel.hide()
        self.assertEqual(c.assess_support('phone')[0].strategy, 'hint')
        self.assertTrue(c.route_vision_event(event))
        self.assertEqual(c.pet.bubble.action_buttons['refocus'].text(), '帮我拆一步')
        c.pet.bubble.action_buttons['refocus'].click()
        self.assertEqual(c.chat_panel.support_card.method, 'hint')


if __name__ == '__main__':
    unittest.main()

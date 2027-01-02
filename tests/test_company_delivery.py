"""Sensor-free desktop interaction, including actual Qt buttons and timer transitions."""
from datetime import datetime, timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from study_pet.focus import Status
from study_pet.history import LOCAL_ZONE
from study_pet.storage import Store
from study_pet.ui import Companion


APP = QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False)


class CompanyDeliveryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.wall = datetime(2026, 12, 28, 10, 0, tzinfo=LOCAL_ZONE)
        self.mono = 1000.
        store = Store(Path(folder.name))
        store.save(model_privacy='rules')
        self.c = c = Companion(store, tray_enabled=False, music_autostart=False)
        c.timer.stop()
        c.session.clock = c.reminder_gate.clock = lambda: self.mono
        c.history.clock = c.session.wall_clock = lambda: self.wall
        c.company.reset_idle()
        c.pet.dismiss_bubble()
        self.bubble = c.pet.bubble
        self.buttons = self.bubble.action_buttons

    def tearDown(self):
        c = self.c
        for fn in (c.shutdown_audio, c.summary_service.shutdown, c.music_controller.shutdown):
            APP.aboutToQuit.disconnect(fn)
        c.shutdown_chat()
        c.shutdown_vision()
        c.shutdown_audio()
        c.shutdown_music()
        c.summary_service.shutdown()
        for widget in (c.session_card, c.companion_settings, c.quick_todo, c.quick_chat,
                       c.chat_panel, c.schedule_panel, c.panel, c.pet):
            if widget:
                widget.hide()
                widget.deleteLater()
        APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        APP.processEvents()

    def advance(self, seconds):
        self.wall += timedelta(seconds=seconds)
        self.mono += seconds
        self.c.on_tick()
        APP.processEvents()

    def history(self, start, minutes):
        session = SimpleNamespace(round_id=uuid4().hex, task='不会出现在邀约里的私人课题',
                                  kind='focus', duration=minutes * 60, started_at=start)
        key = self.c.history.ensure_session(session)
        self.c.history.checkpoint(key, minutes * 60, 'completed', now=start + timedelta(minutes=minutes))

    def settings(self):
        with patch.dict(sys.modules, {'sounddevice': None}):
            self.c.show_companion_settings()
        APP.processEvents()
        return self.c.companion_settings

    def test_first_launch_puzzle_no_timer_or_devices_and_no_duplicate(self):
        c = self.c
        with patch('study_pet.chat_network.ChatClient.start') as send:
            self.advance(120)
            self.assertIsNone(c.company.active)
            self.advance(61)
            self.assertEqual(c.company.active.kind, 'hello')
            key, answer = self.bubble.reminder_id, c.company.active.answer
            self.buttons['reveal'].click()
            self.assertEqual(self.bubble.raw_text, answer)
            self.assertFalse(c.respond_to_reminder(key, 'quiet_day'))
            c.pet.dismiss_bubble()
            self.advance(4*3600)
            self.assertIsNone(c.company.active)
            send.assert_not_called()
        self.assertIsNone(c.vision_controller)
        self.assertIsNone(c.audio_sensing)
        self.assertFalse(c.activity_enabled)
        self.assertIsNone(c.store.get('company_feedback'))

    def test_habit_is_actionable_and_never_starts_timer_itself(self):
        for day in range(1, 4):
            self.history(self.wall - timedelta(days=day), 20)
        self.c.panel.task.setText('留着我写的草稿')
        self.advance(61)
        self.assertEqual(self.c.company.active.kind, 'habit')
        self.assertIn('10:00', self.bubble.raw_text)
        self.assertNotIn('私人', self.bubble.raw_text)
        self.buttons['goal'].click()
        self.assertTrue(self.c.panel.isVisible())
        self.assertEqual(self.c.panel.task.text(), '留着我写的草稿')
        self.assertEqual(self.c.session.status, Status.IDLE)

    def test_rest_invitation_uses_timed_history_and_button_starts_a_break(self):
        for offset in (79, 53, 27):
            self.history(self.wall - timedelta(minutes=offset), 25)
        self.advance(22)
        self.assertEqual(self.c.company.active.kind, 'load')
        self.assertIn('75', self.bubble.raw_text)
        self.assertEqual(self.c.session.status, Status.IDLE)
        self.buttons['pause_now'].click()
        self.assertEqual(self.c.session.kind, 'break')
        self.assertEqual(self.c.session.status, Status.RUNNING)

    def test_quick_chat_invitation_continues_offline_and_keeps_commands(self):
        self.advance(190)
        self.buttons['chat'].click()
        pop = self.c.quick_chat
        self.assertTrue(pop.invitation.isVisible())
        self.assertFalse(pop.composer.toPlainText())
        self.assertFalse(self.c.chat_panel._turns)
        pop.composer.setPlainText('我今天看到了特别好看的晚霞')
        self.assertTrue(pop.submit())
        self.assertIn('画', self.c.chat_panel._turns[-1]['answer'])
        pop.composer.setPlainText('30分钟后，提醒我喝水')
        self.assertTrue(pop.submit())
        self.assertEqual(self.c.schedule.items()[0]['title'], '喝水')
        pop.hide()
        self.assertIsNone(pop.casual_turn)

    def test_hiding_and_resuming_does_not_clobber_unsent_quick_draft(self):
        self.c.show_quick_chat()
        pop = self.c.quick_chat
        pop.composer.setPlainText('暂时没有写完的草稿')
        pop.hide()
        self.advance(190)
        self.buttons['chat'].click()
        self.assertEqual(pop.composer.toPlainText(), '暂时没有写完的草稿')
        self.assertIsNone(pop.casual_turn)

    def test_todo_coalesces_and_undo_cancels(self):
        c = self.c
        c.show_schedule()
        panel = c.schedule_panel
        first = c.schedule.add('todo', '第一件')
        second = c.schedule.add('todo', '第二件')
        panel.set_completed(first, '第一件', True)
        panel.set_completed(first, '第一件', False)
        self.advance(5)
        self.assertFalse(self.bubble.isVisible())
        panel.set_completed(first, '第一件', True)
        panel.set_completed(second, '第二件', True)
        self.advance(3)
        self.assertIn('2 项', self.bubble.raw_text)
        self.assertNotIn('第二件', self.bubble.raw_text)
        self.assertIsNone(self.bubble.reminder_id)
        self.assertIsNone(c.store.get('company_limits'))

    def test_schedule_due_and_nearby_take_priority(self):
        c = self.c
        key = c.schedule.add('event', '开会', start_at=self.wall + timedelta(seconds=200),
                             remind_before_minutes=0)
        self.advance(191)
        self.assertFalse(self.bubble.isVisible())
        self.advance(9)
        self.assertEqual(self.bubble.reminder_id, key)
        self.assertIsNone(c.company.active)
        self.assertIsNone(c.store.get('company_limits'))

    def test_active_chat_blocks_minimized_chat_allows_and_new_round_dismisses(self):
        c = self.c
        c.show_chat()
        APP.processEvents()
        self.advance(190)
        self.assertIsNone(c.company.active)
        c.panel.showMinimized()
        APP.processEvents()
        self.advance(190)
        self.assertEqual(c.company.active.kind, 'hello')
        c.begin()
        self.assertIsNone(c.company.active)
        c.toggle()
        self.advance(200)
        self.assertEqual(c.session.status, Status.PAUSED)
        self.assertIsNone(c.company.active)

    def test_quiet_hidden_off_paused_or_private_never_consumes_budget(self):
        c = self.c
        for disable, enable in (
            (lambda: c.set_care_mode('quiet'), lambda: c.set_care_mode('supportive')),
            (c.pet.hide, c.pet.show),
            (lambda: c.panel.care_enabled.setChecked(False), lambda: c.panel.care_enabled.setChecked(True)),
            (c.toggle_care_snooze, c.toggle_care_snooze),
            (lambda: c.pet.set_bubbles_enabled(False), lambda: c.pet.set_bubbles_enabled(True)),
        ):
            disable()
            self.advance(210)
            self.assertIsNone(c.store.get('company_limits'))
            enable()
        self.wall = self.wall.replace(hour=22)
        self.advance(220)
        self.assertIsNone(c.store.get('company_limits'))

    def test_feedback_capture_starts_at_opt_in_and_reset_removes_it(self):
        d = self.settings()
        d.remember.setChecked(True)
        d.hide()
        self.advance(200)
        self.buttons['pass'].click()
        self.assertLess(self.c.company.policy.weights(self.wall, True)['hello'], 0)
        d.remember.setChecked(False)
        self.assertFalse(self.c.company.policy.weights(self.wall, True))

    def test_yesterday_button_cannot_mute_today_or_act_on_replacement(self):
        c = self.c
        self.advance(190)
        key = self.bubble.reminder_id
        self.wall += timedelta(days=1)
        self.assertFalse(c.respond_to_reminder(key, 'quiet_day'))
        self.assertFalse(c.company.policy.ledger(self.wall).get('quiet'))
        self.advance(190)
        self.assertNotEqual(key, self.bubble.reminder_id)
        self.buttons['quiet_day'].click()
        self.assertTrue(c.company.policy.ledger(self.wall)['quiet'])
        d = self.settings()
        self.assertTrue(d.company_resume.isVisible())
        d.company_resume.click()
        self.assertFalse(c.company.policy.ledger(self.wall)['quiet'])

    def test_preview_and_dispatch_ignore_real_preferences(self):
        c = self.c
        d = self.settings()
        d.example_kind.setCurrentIndex(d.example_kind.findData('load'))
        d.company_preview.click()
        self.assertIn('预览', self.bubble.raw_text)
        self.buttons['pause_now'].click()
        self.assertEqual(c.session.status, Status.IDLE)
        self.assertIsNone(c.store.get('company_limits'))
        self.assertIsNone(c.store.get('company_feedback'))

    def test_enabling_followup_during_a_request_does_not_save_it(self):
        c = self.c
        panel = c.ensure_chat_panel()
        panel.conversation_id = panel.chats.new_conversation('临时对话')
        key = panel.chats.start_turn(panel.conversation_id, '我论文写不下去了', 'chat', 'mock')
        panel.local_turn_started.emit(key)
        panel._turn_id = key
        c.store.save(company_followup=True)
        panel.finish_turn('complete', '继续聊吧')
        self.assertIsNone(c.company.followups.due(self.wall + timedelta(hours=4), True))

    def test_buttons_at_three_pet_sizes_and_no_preview_side_effects(self):
        c = self.c
        d = self.settings()
        for scale in (70, 100, 160):
            c.pet.set_scale(scale)
            for index in range(d.example_kind.count()):
                d.example_kind.setCurrentIndex(index)
                d.company_preview.click()
                bubble = self.bubble
                self.assertIn('预览', bubble.raw_text)
                if bubble.reminder_id:
                    self.assertFalse(bubble.label.geometry().intersects(bubble.actions.geometry()))
                    for row in bubble.action_rows():
                        for name in row:
                            button = self.buttons[name]
                            self.assertTrue(button.isVisible())
                            self.assertLessEqual(button.fontMetrics().horizontalAdvance(button.text()),
                                                 button.width() - 4)
                c.pet.dismiss_bubble()
        self.assertIsNone(c.chat_panel)
        self.assertEqual(c.session.status, Status.IDLE)
        self.assertIsNone(c.store.get('company_limits'))

    def test_no_duplicate_invitation_on_completion_and_empty_form_does_not_start(self):
        c = self.c
        c.panel.duration.setValue(1)
        c.begin()
        c.pet.dismiss_bubble()
        self.advance(60)
        self.assertEqual(c.session.status, Status.COMPLETED)
        self.assertTrue(c.session_card.isVisible())
        self.assertIn('1 分钟', c.company.finish_note())
        self.assertIsNone(c.company.active)
        c.session_card.close()
        APP.processEvents()
        self.advance(300)
        self.assertIsNone(c.company.active)

    def test_covered_bubble_and_stale_click_never_count_as_an_ignore(self):
        c = self.c
        self.advance(190)
        old_key = self.bubble.reminder_id
        c.schedule.add('todo', '截止任务', due_at=self.wall + timedelta(seconds=1))
        self.advance(2)
        self.assertEqual(self.bubble.reminder_kind, 'schedule_due')
        self.assertFalse(c.respond_to_reminder(old_key, 'chat'))
        self.assertIsNone(c.company.active)
        self.assertEqual(c.company.policy.ignore_until, 0)
        self.assertIsNone(c.store.get('company_feedback'))

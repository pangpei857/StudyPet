"""From an offline chat to a later, optional local support card."""
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from study_pet.chat_followup import ChatFollowups
from study_pet.history import LOCAL_ZONE
from study_pet.storage import Store
from study_pet.ui import Companion


APP = QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False)


class ChatFollowupUiTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.wall = datetime(2026, 12, 31, 20, tzinfo=LOCAL_ZONE)
        self.now = 1000.0
        network = patch('study_pet.chat_network.ChatClient.start')
        send = network.start()
        self.addCleanup(network.stop)
        self.addCleanup(send.assert_not_called)

    @contextmanager
    def desktop(self, **settings):
        store = Store(self.directory)
        store.save(model_privacy='rules', company_small_talk=False, **settings)
        c = Companion(store, tray_enabled=False, music_autostart=False)
        c.timer.stop()
        c.session.clock = c.reminder_gate.clock = lambda: self.now
        c.history.clock = c.session.wall_clock = c.memory.clock = lambda: self.wall
        c.company.reset_idle()
        c.pet.dismiss_bubble()
        try:
            yield c
            self.assertIsNone(c.vision_controller)
            self.assertIsNone(c.audio_sensing)
            self.assertFalse(c.activity_enabled)
        finally:
            for fn in (c.shutdown_audio, c.summary_service.shutdown, c.music_controller.shutdown):
                APP.aboutToQuit.disconnect(fn)
            c.shutdown_vision()
            c.shutdown_chat()
            c.shutdown_audio()
            c.shutdown_music()
            c.summary_service.shutdown()
            for timer in (c.pet.canvas._animation, c.pet.canvas._click_timer,
                          c.pet._bubble_timer, c.pet._mood_timer, c.pet._screen_timer):
                timer.stop()
            for widget in (c.companion_settings, c.memory_panel, c.chat_panel, c.panel, c.pet):
                if widget is not None:
                    widget.hide()
                    widget.deleteLater()
            APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            APP.processEvents()

    def say(self, c, text='我最近在写毕业论文的时候一直卡住了'):
        c.show_chat()
        APP.processEvents()
        panel = c.chat_panel
        panel.composer.setPlainText(text)
        self.assertTrue(panel.send())
        self.assertEqual(panel._turns[-1]['status'], 'complete')
        c.panel.hide()
        c.pet.dismiss_bubble()
        APP.processEvents()
        return panel

    def advance(self, c, seconds):
        self.now += seconds
        self.wall += timedelta(seconds=seconds)
        c.on_tick()
        APP.processEvents()

    def settings(self, c):
        with patch.dict(sys.modules, {'sounddevice': None}):
            c.show_companion_settings()
        return c.companion_settings

    def pending(self):
        return ChatFollowups(self.directory).due(self.wall + timedelta(hours=13), True)

    def test_restart_and_hint_button_open_local_writing_card_without_sending(self):
        with self.desktop(company_followup=True) as c:
            panel = self.say(c)
            original = panel.conversation_id
            self.assertIsNotNone(self.pending())
            self.advance(c, 300)
            self.assertIsNone(c.company.active)

        self.wall += timedelta(hours=13)
        # Simulate a fresh process, including loss of the in-memory transcript.
        with patch.dict('study_pet.chat_store._LIVE_TURNS', clear=True), self.desktop() as c:
            c.panel.task.setText('调试代码')
            self.advance(c, 61)
            bubble = c.pet.bubble
            self.assertEqual(bubble.reminder_kind, 'daily_company')
            self.assertEqual(bubble.strategy, 'followup')
            self.assertIn('昨天提到的论文', bubble.raw_text)
            self.assertNotIn('毕业', bubble.raw_text)
            self.assertIsNone(c.chat_panel)
            self.assertTrue(bubble.action_buttons['hint_step'].isVisible())
            bubble.action_buttons['hint_step'].click()
            APP.processEvents()
            card = c.chat_panel.support_card
            self.assertTrue(card.isVisible())
            self.assertEqual((card.method, card.task), ('hint', '写论文'))
            self.assertIn('证据', card.step.text())
            self.assertEqual(c.panel.task.text(), '调试代码')
            saved, = c.chat_panel.chats.turns(original)
            self.assertEqual((saved['user_text'], saved['answer']), ('', ''))
            self.assertEqual(len(c.chat_panel.chats.conversations()), 1)
            self.assertIsNone(self.pending())

    def test_default_off_does_not_mine_old_chat_and_disabling_forgets_new_topic(self):
        with self.desktop() as c:
            self.say(c)
            d = self.settings(c)
            self.assertFalse(d.followup.isChecked())
            d.followup.click()
            self.assertTrue(c.company.can_follow)
            d.hide()
            self.assertIsNone(self.pending())
            self.say(c)
            self.assertIsNotNone(self.pending())
            d.followup.click()
            self.assertFalse(c.company.can_follow)
            d.followup.click()
            self.assertIsNone(self.pending())
            self.advance(c, 13 * 3600)
            self.assertIsNone(c.company.active)

    def test_memory_controls_and_explicit_resolution_invalidate_the_pending_invitation(self):
        with self.desktop(company_followup=True) as c:
            self.say(c)
            self.say(c, '论文已经写完了')
            self.assertIsNone(self.pending())
            self.say(c)
            self.assertIsNotNone(self.pending())
            c.show_memory()
            c.memory_panel.enabled.click()
            self.assertFalse(c.company.can_follow)
            self.assertIsNone(self.pending())
            c.memory_panel.enabled.click()
            c.panel.hide()
            self.say(c)
            self.assertIsNotNone(self.pending())
            c.show_memory()
            with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
                c.memory_panel.clear_memory()
            self.assertIsNone(self.pending())

    def test_chat_in_progress_defers_and_solved_does_not_reopen_the_chat(self):
        with self.desktop(company_followup=True) as c:
            panel = self.say(c)
            c.show_chat()
            self.advance(c, 13 * 3600)
            self.assertIsNone(c.company.active)
            self.assertIsNotNone(self.pending())
            c.panel.hide()
            APP.processEvents()
            self.advance(c, 61)
            bubble = c.pet.bubble
            self.assertTrue(bubble.action_buttons['solved'].isVisible())
            key = bubble.reminder_id
            bubble.action_buttons['solved'].click()
            self.assertIsNone(c.company.active)
            self.assertFalse(panel.isVisible())
            self.assertFalse(c.respond_to_reminder(key, 'hint_step'))
            self.assertEqual(len(panel.chats.turns(panel.conversation_id)), 1)
            self.assertIsNone(self.pending())
            c.pet.dismiss_bubble()
            self.advance(c, 24 * 3600)
            self.assertIsNone(c.company.active)

    def test_followup_preserves_edited_draft_and_opening_support_is_not_another_turn(self):
        with self.desktop(company_followup=True) as c:
            panel = self.say(c, '这篇论文看不懂')
            draft = '稍后我要自己编辑这条草稿'
            panel.composer.setPlainText(draft)
            self.advance(c, 13 * 3600)
            self.assertEqual(c.pet.bubble.strategy, 'followup')
            c.pet.bubble.action_buttons['hint_step'].click()
            self.assertEqual(panel.support_card.task, '阅读文献')
            self.assertIn('作者', panel.support_card.step.text())
            self.assertEqual(panel.composer.toPlainText(), draft)
            self.assertEqual(len(panel.chats.turns(panel.conversation_id)), 1)
            self.assertIsNone(self.pending())

"""Step 1 UX simplification and bug-fix regression tests."""
from datetime import datetime
from pathlib import Path
import tempfile
import unittest

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QInputMethodEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from study_pet.chat_fixture import ANSWER, local_model
from study_pet.history import LOCAL_ZONE
from study_pet.storage import Store
from study_pet.ui import Companion, STYLE


APP = QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False)
APP.setStyleSheet(STYLE)


def wait_until(predicate, milliseconds=8000):
    elapsed = 0
    while not predicate() and elapsed < milliseconds:
        QTest.qWait(20)
        elapsed += 20
    if not predicate():
        raise AssertionError('Timed out waiting for condition')


class Step1UxAndBugFixTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='momo-step1-')
        self.now = datetime(2026, 12, 3, 10, 0, tzinfo=LOCAL_ZONE)
        self.c = Companion(Store(Path(self.temp.name)), tray_enabled=False, music_autostart=False)
        self.c.timer.stop()
        self.c.history.clock = lambda: self.now
        self.c.schedule.clock = lambda: self.now

    def tearDown(self):
        c = self.c
        c.timer.stop()
        APP.aboutToQuit.disconnect(c.shutdown_audio)
        APP.aboutToQuit.disconnect(c.summary_service.shutdown)
        c.shutdown_vision()
        c.shutdown_chat()
        c.shutdown_audio()
        c.shutdown_music()
        c.summary_service.shutdown()
        for timer in (
            c.pet.canvas._animation,
            c.pet.canvas._click_timer,
            c.pet._bubble_timer,
            c.pet._mood_timer,
            c.pet._screen_timer,
        ):
            timer.stop()
        for widget in (
            c.quick_chat,
            c.quick_todo,
            c.schedule_panel,
            c.memory_panel,
            c.chat_panel,
            c.panel,
            c.pet,
        ):
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        APP.processEvents()
        self.temp.cleanup()

    def test_refresh_review_handles_schedule_todos_without_keyerror(self):
        self.c.schedule.add('todo', '整理实验报告')
        self.c.schedule.add('event', '下午组会', start_at='2026-12-03 15:00')
        self.c.long_memory.remember('open_question', '矩阵求导链式法则')
        self.c.refresh_review()
        text = self.c.panel.review_items.text()
        self.assertIn('整理实验报告', text)
        self.assertIn('下午组会', text)
        self.assertIn('矩阵求导链式法则', text)

    def test_todo_completion_and_deletion_sync_long_term_memory(self):
        self.assertIn('已加入', self.c.execute_chat_action({'type': 'add_todo', 'title': '写周报'}))
        self.assertEqual(self.c.long_memory.items('todo')[0]['status'], 'open')
        self.assertIn('已标记完成', self.c.execute_chat_action({'type': 'complete_task', 'title': '写周报'}))
        self.assertEqual(self.c.long_memory.items('todo')[0]['status'], 'done')

        self.assertIn('已加入', self.c.execute_chat_action({'type': 'add_todo', 'title': '买咖啡'}))
        self.c.show_quick_todo()
        row = self.c.schedule.find_open_by_title('买咖啡')[0]
        self.c.quick_todo._delete_item(row['id'], row['title'])
        self.assertFalse(any(i['content'] == '买咖啡' for i in self.c.long_memory.items('todo')))

    def test_study_care_snooze_does_not_silence_schedule_alarms(self):
        self.c.reminder_gate.toggle_snooze()
        self.assertTrue(self.c.reminder_gate.snoozed)
        self.c.schedule.add('event', '重要会议', start_at='2026-12-03 10:10')
        self.c._last_schedule_scan = -float('inf')
        self.c.scan_schedule()
        self.assertEqual(self.c.pet.bubble.reminder_kind, 'schedule_due')
        self.assertIn('重要会议', self.c.pet.bubble.raw_text)

    def test_daily_repeat_advances_when_acknowledged(self):
        key = self.c.schedule.add('event', '每日站会', start_at='2026-12-03 10:05', remind_before_minutes=5, repeat_rule='daily')
        self.c._last_schedule_scan = -float('inf')
        self.c.scan_schedule()
        self.assertEqual(self.c.pet.bubble.reminder_id, key)
        self.assertTrue(self.c.respond_to_reminder(key, 'schedule_ack'))
        open_events = self.c.schedule.items(status='open', kind='event')
        self.assertEqual(len(open_events), 1)
        self.assertNotEqual(open_events[0]['id'], key)
        next_start = datetime.fromisoformat(open_events[0]['start_at']).astimezone(LOCAL_ZONE)
        self.assertEqual((next_start.day, next_start.hour, next_start.minute), (4, 10, 5))

    def test_multiple_due_reminders_queue_without_overwriting_active_bubble(self):
        first = self.c.schedule.add('event', '第一个会', start_at='2026-12-03 10:05', remind_before_minutes=5)
        second = self.c.schedule.add('event', '第二个会', start_at='2026-12-03 10:06', remind_before_minutes=6)
        self.c._last_schedule_scan = -float('inf')
        self.c.scan_schedule()
        self.assertEqual(self.c.pet.bubble.reminder_id, first)
        self.c._last_schedule_scan = -float('inf')
        self.c.scan_schedule()
        self.assertEqual(self.c.pet.bubble.reminder_id, first)
        self.assertIsNone(self.c.schedule.item(second)['reminded_at'])
        self.assertTrue(self.c.respond_to_reminder(first, 'schedule_ack'))
        self.c.scan_schedule()
        self.assertEqual(self.c.pet.bubble.reminder_id, second)

    def test_pet_capsule_bar_fits_all_scales_and_updates_todo_count(self):
        pet = self.c.pet
        self.c.schedule.add('todo', '待办一')
        self.c.schedule.add('todo', '待办二')
        self.c.refresh()
        self.assertEqual(pet.todo_badge.text(), '待办 2')
        for scale in (70, 100, 160):
            pet.set_scale(scale)
            APP.processEvents()
            r1, r2, r3 = pet.chat_badge.geometry(), pet.todo_badge.geometry(), pet.badge.geometry()
            self.assertFalse(r1.intersects(r2))
            self.assertFalse(r2.intersects(r3))
            self.assertTrue(pet.rect().contains(r1))
            self.assertTrue(pet.rect().contains(r2))
            self.assertTrue(pet.rect().contains(r3))

    def test_quick_chat_enter_sends_shift_enter_newlines_and_streams(self):
        self.c.pet.chat_badge.click()
        qc = self.c.quick_chat
        self.assertIsNotNone(qc)
        self.assertTrue(qc.isVisible())
        self.assertFalse(self.c.panel.isVisible())

        # Shift+Enter adds a newline instead of sending.
        qc.composer.setPlainText('第一行')
        qc.composer.moveCursor(qc.composer.textCursor().MoveOperation.End)
        QTest.keyClick(qc.composer, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
        self.assertIn('\n', qc.composer.toPlainText())
        self.assertEqual(self.c.chat_panel.chats.conversations(), [])

        # IME composing Enter must not send prematurely.
        qc.composer.setPlainText('明天下午三点我要开组会')
        qc.composer.inputMethodEvent(QInputMethodEvent('ni', []))
        QTest.keyClick(qc.composer, Qt.Key.Key_Return)
        self.assertEqual(self.c.schedule.items(), [])
        qc.composer.inputMethodEvent(QInputMethodEvent('', []))

        # Plain Enter runs local desk command without API key.
        QTest.keyClick(qc.composer, Qt.Key.Key_Return)
        self.assertEqual(len(self.c.schedule.items()), 1)
        self.assertEqual(qc.composer.toPlainText(), '')
        self.assertEqual(self.c.pet.todo_badge.text(), '待办 1')

        # Streaming reply via DeepSeek fixture updates QuickChatPopup live.
        with local_model() as (server, base):
            self.c.chat_panel.base_edit.setText(base)
            self.c.chat_panel.key_edit.setText('test-key')
            self.assertTrue(self.c.chat_panel.save_config())
            qc.composer.setPlainText('随便聊两句')
            QTest.keyClick(qc.composer, Qt.Key.Key_Return)
            wait_until(lambda: not self.c.chat_panel.client.busy)
            self.assertIn(ANSWER, qc.transcript.toPlainText())

    def test_quick_todo_popup_adds_completes_and_focuses(self):
        self.c.pet.todo_badge.click()
        qt = self.c.quick_todo
        self.assertIsNotNone(qt)
        self.assertTrue(qt.isVisible())
        qt.input.setText('复盘本周实验数据')
        QTest.keyClick(qt.input, Qt.Key.Key_Return)
        self.assertEqual(len(self.c.schedule.items(status='open')), 1)
        self.assertEqual(self.c.pet.todo_badge.text(), '待办 1')
        item = self.c.schedule.items(status='open')[0]
        qt._complete_item(item['id'], item['title'])
        self.assertEqual(self.c.schedule.open_count(), 0)
        self.assertEqual(self.c.pet.todo_badge.text(), '待办')

    def test_streamlined_context_menu_keeps_camera_and_actions_accessible(self):
        top_texts = [a.text() for a in self.c.tray_menu.actions() if not a.isSeparator()]
        self.assertLessEqual(len(top_texts), 8)
        for expected in ('快速聊天', '待办与日程', '视觉陪伴 · 摄像头', '互动动作', '桌宠与高级设置', '退出桌宠'):
            self.assertIn(expected, top_texts)


if __name__ == '__main__':
    unittest.main()

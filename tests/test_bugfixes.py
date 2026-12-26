"""Regression tests for reliability, lifecycle, and UI bugs."""
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from study_pet.cat_animation import animations
from study_pet.chat_ui import ChatPanel
from study_pet.history import LOCAL_ZONE
from study_pet.long_term_memory import LongTermMemory
from study_pet.memory_extractor import MemoryExtractor
from study_pet.persona_profile import PersonaProfile
from study_pet.schedule import ScheduleStore
from study_pet.storage import Store
from study_pet.ui import PetWindow

APP = QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False)


class BugfixRegressionTests(unittest.TestCase):
    def test_bubble_replaces_same_size_reminder_without_stacking_buttons(self):
        pet = PetWindow()
        try:
            pet.say('第一条提醒文本\n第二行文字', 'remind', reminder=('r1', 'distracted'))
            first_size = pet.bubble.size()
            pet.say('第二条提醒文本\n第二行文字', 'remind', reminder=('r2', 'schedule_due'))
            self.assertEqual(pet.bubble.size(), first_size)
            rects = [
                pet.bubble.action_buttons[k].geometry()
                for k in ('schedule_done', 'schedule_snooze', 'schedule_focus', 'schedule_ack')
            ]
            for i in range(len(rects)):
                for j in range(i + 1, len(rects)):
                    self.assertFalse(rects[i].intersects(rects[j]), f'Overlapping buttons {i} and {j}')
        finally:
            pet.hide()
            pet.deleteLater()
            APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            APP.processEvents()

    def test_turn_completed_signal_passes_skip_extract_to_memory_extractor(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory))
            memory = LongTermMemory(directory)
            persona = PersonaProfile(directory)
            extractor = MemoryExtractor(store, persona, memory, debounce_ms=5000)
            panel = ChatPanel(store)
            try:
                panel.turn_completed.connect(extractor.observe_turn)
                panel.turn_completed.emit('t1', '明天下午三点提醒我开组会', '已加入日程。', True)
                self.assertEqual(extractor._pending, [])
            finally:
                extractor.shutdown()
                panel.shutdown()
                panel.deleteLater()
                APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                APP.processEvents()

    def test_long_term_memory_edit_duplicate_supersede_open_and_wildcard(self):
        with tempfile.TemporaryDirectory() as directory:
            mem = LongTermMemory(directory)
            first = mem.remember('preference', '回复简短一点')
            second = mem.remember('preference', '先给结论再展开')
            self.assertFalse(mem.edit(second, '回复简短一点'))
            self.assertEqual(mem.error, '')
            self.assertIsNotNone(mem.item(first))

            old_q = mem.remember('open_question', '傅里叶变换的物理意义是什么')
            new_q = mem.supersede('open_question', '傅里叶变换', '拉普拉斯变换和傅里叶变换的区别')
            self.assertIsNone(mem.item(old_q))
            self.assertIsNotNone(mem.item(new_q))

            self.assertEqual(mem.search('%'), [])

    def test_overdue_repeating_schedule_advances_into_future(self):
        with tempfile.TemporaryDirectory() as directory:
            now = datetime(2026, 12, 10, 10, 0, tzinfo=LOCAL_ZONE)
            sched = ScheduleStore(directory, clock=lambda: now)
            item_id = sched.add('event', '每日英语', start_at='2026-12-01 09:00', repeat_rule='daily')
            next_id = sched.complete(item_id)
            self.assertNotEqual(item_id, next_id)
            next_item = sched.item(next_id)
            next_start = datetime.fromisoformat(next_item['start_at']).astimezone(LOCAL_ZONE)
            self.assertGreater(next_start, now)
            self.assertLessEqual(next_start - now, timedelta(days=1))

    def test_chat_tool_followup_keeps_stop_enabled_and_composer_readonly(self):
        class FakeClient:
            def __init__(self):
                self.busy = False
                self.started = 0

            def start(self, *args, **kwargs):
                self.busy = True
                self.started += 1

            def stop(self):
                self.busy = False

        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory))
            panel = ChatPanel(store, tool_executor=lambda name, args: {'ok': True, 'message': '已执行'})
            try:
                fake = FakeClient()
                panel.client = fake
                panel.conversation_id = panel.chats.new_conversation('测试工具')
                panel._turn_id = panel.chats.start_turn(panel.conversation_id, '记个待办', 'chat', 'test')
                panel._turns = panel.chats.turns(panel.conversation_id)
                panel._tool_messages = [{'role': 'system', 'content': 'sys'}]
                panel._active_key = 'k'
                panel.on_tool_calls('', [{'id': 'c1', 'function': {'name': 'create_schedule', 'arguments': '{}'}}], '')
                self.assertTrue(panel.stop_button.isEnabled())
                self.assertTrue(panel.composer.isReadOnly())
                self.assertFalse(panel.new_button.isEnabled())
            finally:
                panel.shutdown()
                panel.deleteLater()
                APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                APP.processEvents()

    def test_pet_action_crossfade_keeps_solid_alpha_without_transparency_dip(self):
        import time
        pet = PetWindow()
        try:
            pet.show()
            APP.processEvents()
            canvas = pet.canvas
            self.assertEqual(animations()['idle'].fps, 24)
            canvas.set_action('pet')
            self.assertIsNotNone(canvas._crossfade)
            outgoing, _, duration = canvas._crossfade
            # Force exact midpoint (t=0.5) of cross-fade and verify solid cat center stays opaque (no alpha dip)
            canvas._crossfade = (outgoing, time.monotonic() - duration * 0.5, duration)
            mid_img = canvas.grab().toImage()
            view = canvas.reference_bounds()
            cx = round(view.x() + 140 / 280 * view.width())
            cy = round(view.y() + 210 / 300 * view.height())
            self.assertGreaterEqual(mid_img.pixelColor(cx, cy).alpha(), 250)
        finally:
            pet.hide()
            pet.deleteLater()
            APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            APP.processEvents()

    def test_three_stage_rest_enters_loops_exits_and_cancels_cleanly(self):
        import time
        pet = PetWindow()
        try:
            pet.show()
            APP.processEvents()
            canvas = pet.canvas
            clips = animations()
            self.assertIn('rest_enter', clips)
            self.assertIn('rest_exit', clips)
            # Enter rest: starts in rest_enter while reporting mood == 'rest'
            canvas.set_action('rest')
            self.assertEqual(canvas.mood, 'rest')
            self.assertEqual(canvas._rest_phase, 'enter')
            self.assertEqual(canvas._active_clip(time.monotonic())[0], 'rest_enter')
            # Advance past rest_enter -> switches seamlessly to rest breathing loop
            canvas._mood_started -= clips['rest_enter'].milliseconds / 1000 + 0.05
            canvas.advance()
            self.assertEqual(canvas.mood, 'rest')
            self.assertEqual(canvas._rest_phase, 'loop')
            self.assertEqual(canvas._active_clip(time.monotonic())[0], 'rest')
            # Exit rest -> plays rest_exit while mood returns to 'idle'
            canvas.clear_action()
            self.assertEqual(canvas.mood, 'idle')
            self.assertIsNotNone(canvas._rest_exit)
            self.assertEqual(canvas._active_clip(time.monotonic())[0], 'rest_exit')
            # Interrupting rest_exit with another action cancels cleanly
            canvas.set_action('care')
            self.assertIsNone(canvas._rest_exit)
            self.assertEqual(canvas.mood, 'care')
        finally:
            pet.hide()
            pet.deleteLater()
            APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            APP.processEvents()


if __name__ == '__main__':
    unittest.main()

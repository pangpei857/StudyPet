"""Step 2 native tool-calling, schedule management, and lossless undo tests."""
from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest

from PySide6.QtCore import QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from study_pet.chat_core import (
    CHAT_TOOLS,
    ChatConfig,
    CompletionParser,
    explicit_reminder_request,
    request_body,
)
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
        raise AssertionError('Timed out waiting for chat completion')


class Step2CoreTests(unittest.TestCase):
    def test_sse_parser_accumulates_fragmented_multi_tool_calls(self):
        parser = CompletionParser()
        events = [
            {'choices': [{'delta': {'reasoning_content': '思考一下'}}]},
            {'choices': [{'delta': {'tool_calls': [
                {'index': 0, 'id': 'call_a', 'type': 'function', 'function': {'name': 'create_schedule', 'arguments': '{"kind":"event",'}},
            ]}}]},
            {'choices': [{'delta': {'tool_calls': [
                {'index': 0, 'function': {'arguments': '"title":"组会","start_at":"2026-12-04 15:00"}'}},
                {'index': 1, 'id': 'call_b', 'type': 'function', 'function': {'name': 'create_schedule', 'arguments': '{"kind":"todo","title":"买咖啡"}'}},
            ]}, 'finish_reason': 'tool_calls'}]},
        ]
        payload = ''.join('data: ' + json.dumps(e, ensure_ascii=False) + '\n\n' for e in events).encode() + b'data: [DONE]\n\n'
        for byte in payload:
            parser.feed(bytes([byte]))
        self.assertTrue(parser.done)
        self.assertEqual(parser.answer, '')
        self.assertEqual(parser.reasoning_text, '思考一下')
        self.assertEqual(len(parser.tool_calls), 2)
        self.assertEqual(parser.tool_calls[0]['id'], 'call_a')
        self.assertEqual(json.loads(parser.tool_calls[0]['function']['arguments'])['title'], '组会')
        self.assertEqual(json.loads(parser.tool_calls[1]['function']['arguments'])['title'], '买咖啡')

    def test_request_body_handles_third_party_providers_and_tools(self):
        deepseek = ChatConfig(base_url='https://api.deepseek.com', model='deepseek-flash', thinking=False)
        body_ds = request_body(deepseek, [{'role': 'user', 'content': 'hi'}], tools=CHAT_TOOLS)
        self.assertEqual(body_ds['thinking'], {'type': 'disabled'})
        self.assertEqual(body_ds['tool_choice'], 'auto')
        self.assertTrue(len(body_ds['tools']) >= 5)

        other = ChatConfig(base_url='http://127.0.0.1:11434/v1', model='qwen3', thinking=False)
        body_other = request_body(other, [{'role': 'user', 'content': 'hi'}], tools=CHAT_TOOLS)
        self.assertNotIn('thinking', body_other)

    def test_natural_reminder_phrases_recognized_and_questions_rejected(self):
        for phrase in (
            '帮我设个提醒，明天吃饭',
            '明天下午三点我要开组会',
            '明天9点记得提醒我交周报',
            '半小时后叫我喝水',
            '记一下周五下午2点交材料',
        ):
            self.assertTrue(explicit_reminder_request(phrase), phrase)
        for question in (
            '怎么设置提醒？',
            '能不能帮我设置提醒吗',
            '如果明天提醒我会不会太吵',
            '明天不要提醒我了',
        ):
            self.assertFalse(explicit_reminder_request(question), question)


class Step2IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='momo-step2-')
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

    def configure_chat(self, base):
        panel = self.c.ensure_chat_panel()
        panel.base_edit.setText(base)
        panel.key_edit.setText('test-key')
        self.assertTrue(panel.save_config())
        return panel

    def test_batch_tool_calls_auto_save_and_undo_in_quick_chat(self):
        with local_model() as (server, base):
            panel = self.configure_chat(base)
            self.c.show_quick_chat()
            qc = self.c.quick_chat

            server.tool_plan = [
                {
                    'tool_calls': [
                        {'id': 'c1', 'name': 'create_schedule', 'arguments': {'kind': 'event', 'title': '上午周会', 'start_at': '2026-12-04 10:00', 'remind_minutes': 0}},
                        {'id': 'c2', 'name': 'create_schedule', 'arguments': {'kind': 'event', 'title': '交项目报告', 'start_at': '2026-12-04 15:00', 'remind_minutes': 15}},
                        {'id': 'c3', 'name': 'create_schedule', 'arguments': {'kind': 'todo', 'title': '买美式咖啡'}},
                    ],
                },
                {'content': '好哒，明天的周会、交报告和买咖啡都记好了！'},
            ]

            qc.composer.setPlainText('明天上午10点周会，下午3点交项目报告，顺便加个买美式咖啡')
            self.assertTrue(qc.submit())
            wait_until(lambda: not panel.client.busy)

            self.assertEqual(len(server.requests), 2)
            self.assertEqual(self.c.schedule.open_count(), 3)
            self.assertEqual(self.c.pet.todo_badge.text(), '待办 3')
            self.assertIn('都记好了', qc.transcript.toPlainText())
            _, receipts = panel.latest_receipts()
            self.assertEqual(len(receipts), 3)
            self.assertTrue(qc.receipt_area.isVisible())

            # Undo the second receipt (交项目报告)
            self.assertTrue(panel.undo_receipt(receipts[1]))
            self.assertEqual(self.c.schedule.open_count(), 2)
            self.assertEqual(self.c.pet.todo_badge.text(), '待办 2')
            self.assertEqual(self.c.schedule.find_open_by_title('交项目报告'), [])
            self.assertTrue(receipts[1]['undone'])

    def test_schedule_context_injected_and_update_delete_complete_undo(self):
        with local_model() as (server, base):
            panel = self.configure_chat(base)
            meeting_id = self.c.schedule.add('event', '产品评审会', start_at='2026-12-04 15:00', remind_before_minutes=0)
            daily_id = self.c.schedule.add('event', '每日站会', start_at='2026-12-04 09:30', remind_before_minutes=0, repeat_rule='daily')

            # 1. Reschedule via tool call, verify schedule context was sent, then undo
            server.tool_plan = [
                {'tool_calls': [{'id': 'u1', 'name': 'update_schedule', 'arguments': {'target': meeting_id[:8], 'start_at': '2026-12-04 16:30'}}]},
                {'content': '已经把产品评审会改到明天 16:30 了。'},
            ]
            self.assertTrue(panel.send_text('把明天的评审会改到下午4点半', from_quick=True))
            wait_until(lambda: not panel.client.busy)
            self.assertIn('产品评审会', server.requests[0]['messages'][0]['content'])
            updated = self.c.schedule.item(meeting_id)
            self.assertEqual(datetime.fromisoformat(updated['start_at']).astimezone(LOCAL_ZONE).strftime('%H:%M'), '16:30')
            _, receipts = panel.latest_receipts()
            self.assertTrue(panel.undo_receipt(receipts[0]))
            restored = self.c.schedule.item(meeting_id)
            self.assertEqual(datetime.fromisoformat(restored['start_at']).astimezone(LOCAL_ZONE).strftime('%H:%M'), '15:00')

            # 2. Complete repeating event via tool call, then undo deletes spawned next instance
            server.tool_plan = [
                {'tool_calls': [{'id': 'd1', 'name': 'complete_schedule', 'arguments': {'target': '每日站会'}}]},
                {'content': '每日站会已完成，明天的也排好了。'},
            ]
            self.assertTrue(panel.send_text('站会开完了', from_quick=True))
            wait_until(lambda: not panel.client.busy)
            self.assertEqual(self.c.schedule.item(daily_id)['status'], 'done')
            self.assertEqual(len(self.c.schedule.find_open_by_title('每日站会')), 1)
            _, receipts = panel.latest_receipts()
            self.assertTrue(panel.undo_receipt(receipts[0]))
            self.assertEqual(self.c.schedule.item(daily_id)['status'], 'open')
            self.assertEqual(len(self.c.schedule.find_open_by_title('每日站会')), 1)
            self.assertEqual(self.c.schedule.find_open_by_title('每日站会')[0]['id'], daily_id)

            # 3. Delete via tool call, then undo restores exact item
            server.tool_plan = [
                {'tool_calls': [{'id': 'x1', 'name': 'delete_schedule', 'arguments': {'target': '产品评审会'}}]},
                {'content': '已经帮你取消并删掉了产品评审会。'},
            ]
            self.assertTrue(panel.send_text('明天的产品评审会取消了，删掉吧', from_quick=True))
            wait_until(lambda: not panel.client.busy)
            self.assertIsNone(self.c.schedule.item(meeting_id))
            _, receipts = panel.latest_receipts()
            self.assertTrue(panel.undo_receipt(receipts[0]))
            self.assertIsNotNone(self.c.schedule.item(meeting_id))
            self.assertEqual(self.c.schedule.item(meeting_id)['title'], '产品评审会')

    def test_fallback_when_provider_rejects_tools(self):
        with local_model() as (server, base):
            panel = self.configure_chat(base)
            server.mode = 'reject_tools'
            self.assertTrue(panel.send_text('你好呀，今天有点累', from_quick=True))
            wait_until(lambda: not panel.client.busy)
            self.assertEqual(len(server.requests), 2)
            self.assertIn('tools', server.requests[0])
            self.assertNotIn('tools', server.requests[1])
            self.assertIn(ANSWER, panel.transcript.toPlainText())

    def test_offline_desk_command_produces_undoable_receipt(self):
        self.c.show_quick_chat()
        qc = self.c.quick_chat
        qc.composer.setPlainText('明天下午三点我要开组会')
        self.assertTrue(qc.submit())
        self.assertEqual(self.c.schedule.open_count(), 1)
        _, receipts = self.c.chat_panel.latest_receipts()
        self.assertEqual(len(receipts), 1)
        self.assertTrue(qc.receipt_area.isVisible())
        self.assertTrue(self.c.chat_panel.undo_receipt(receipts[0]))
        self.assertEqual(self.c.schedule.open_count(), 0)
        self.assertEqual(self.c.pet.todo_badge.text(), '待办')

    def test_legacy_action_multi_item_and_date_only_auto_save(self):
        panel = self.c.ensure_chat_panel()
        panel.conversation_id = panel.chats.new_conversation('批量提醒')
        turn = panel.chats.start_turn(panel.conversation_id, '明天上午10点开会，记得明天交周报', 'chat', 'test')
        panel._turn_id = turn
        panel._turns = panel.chats.turns(panel.conversation_id)
        panel._purpose = 'chat'
        panel._testing = False
        panel.on_complete(
            '好的，两件事都帮你记下来。\n'
            '<<ACTION {"type":"add_event","title":"部门例会","start_at":"2026-12-04 10:00","remind_minutes":0}>>\n'
            '<<ACTION {"type":"add_todo","title":"提交周报","due_at":"2026-12-04"}>>',
            'stop',
        )
        self.assertEqual(self.c.schedule.open_count(), 2)
        _, receipts = panel.latest_receipts()
        self.assertEqual(len(receipts), 2)
        todo = self.c.schedule.find_open_by_title('提交周报')[0]
        self.assertEqual(datetime.fromisoformat(todo['due_at']).astimezone(LOCAL_ZONE).strftime('%H:%M'), '09:00')


if __name__ == '__main__':
    unittest.main()

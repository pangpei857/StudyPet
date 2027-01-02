"""Tests for zero-API offline companion chat, local LLM no-key transport, and provider presets."""
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from PySide6.QtCore import QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from study_pet.chat_core import (
    ChatConfig,
    detect_provider_preset,
    endpoint_label,
    is_local_endpoint,
)
from study_pet.chat_fixture import ANSWER, local_model
from study_pet.chat_network import ChatClient, LocalModelProbe
from study_pet.history import LOCAL_ZONE
from study_pet.schedule import display as schedule_display
from study_pet.storage import Store
from study_pet.ui import STYLE, Companion

APP = QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False)
APP.setStyleSheet(STYLE)


def wait_until(predicate, milliseconds=6000):
    elapsed = 0
    while not predicate() and elapsed < milliseconds:
        QTest.qWait(20)
        elapsed += 20
    if not predicate():
        raise AssertionError('Timed out waiting for async condition')


class LocalEndpointAndPresetTests(unittest.TestCase):
    def test_is_local_endpoint_only_trusts_loopback_hosts(self):
        for ok in (
            'http://127.0.0.1:11434/v1',
            'http://localhost:1234/v1',
            'http://[::1]:8080/v1',
            'https://localhost:8443/v1',
        ):
            self.assertTrue(is_local_endpoint(ok), ok)
        for remote in (
            'https://api.deepseek.com',
            'https://127.0.0.1.evil.example/v1',
            'http://192.168.1.10:11434/v1',
            'file:///etc/passwd',
            '',
        ):
            self.assertFalse(is_local_endpoint(remote), remote)

    def test_provider_preset_detection_and_labels(self):
        self.assertEqual(detect_provider_preset('https://api.deepseek.com'), 'deepseek')
        self.assertEqual(detect_provider_preset('https://api.siliconflow.cn/v1'), 'siliconflow')
        self.assertEqual(detect_provider_preset('https://open.bigmodel.cn/api/paas/v4'), 'bigmodel')
        self.assertEqual(detect_provider_preset('http://127.0.0.1:11434/v1'), 'ollama')
        self.assertEqual(detect_provider_preset('http://127.0.0.1:1234/v1'), 'lmstudio')
        self.assertEqual(endpoint_label('http://127.0.0.1:11434/v1'), '本地离线模型')
        self.assertEqual(endpoint_label('https://api.siliconflow.cn/v1'), '硅基流动')

    def test_loopback_chat_client_streams_without_api_key_while_remote_requires_key(self):
        client = ChatClient()
        try:
            with self.assertRaises(ValueError):
                client.start(ChatConfig(base_url='https://api.deepseek.com'), '', [{'role': 'user', 'content': 'hi'}])
            with local_model() as (server, base):
                completed = []
                client.completed.connect(lambda *args: completed.append(args))
                cfg = ChatConfig(base_url=base, model='qwen2.5:3b')
                self.assertTrue(client.start(cfg, '', [{'role': 'user', 'content': '你好'}]))
                wait_until(lambda: not client.busy)
                self.assertEqual(completed[-1][0], ANSWER)
                self.assertTrue(client.start(cfg, '', [{'role': 'user', 'content': '测试'}], probe=True))
                wait_until(lambda: not client.busy)
                self.assertEqual(completed[-1][0], '连接成功')
        finally:
            client.deleteLater()
            APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_local_model_probe_discovers_custom_loopback_openai_models(self):
        class ModelsHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == '/v1/models':
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({'data': [{'id': 'qwen2.5:3b'}, {'id': 'qwen3:4b'}]}).encode())
                else:
                    self.send_response(404)
                    self.end_headers()

        server = ThreadingHTTPServer(('127.0.0.1', 0), ModelsHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        probe = LocalModelProbe()
        found = []
        probe.discovered.connect(found.append)
        try:
            base = f'http://127.0.0.1:{server.server_port}/v1'
            probe.scan(custom_base=base)
            wait_until(lambda: bool(found))
            matched = [item for item in found[-1] if item['base_url'] == base]
            self.assertEqual(len(matched), 1)
            self.assertEqual(matched[0]['models'], ['qwen2.5:3b', 'qwen3:4b'])
        finally:
            probe.cancel()
            probe.deleteLater()
            server.shutdown()
            server.server_close()
            thread.join(2)


class OfflineCompanionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='momo-offline-chat-')
        self.store = Store(Path(self.temp.name))
        self.c = Companion(self.store, tray_enabled=False, music_autostart=False)
        self.c.timer.stop()
        self.fixed_now = datetime(2026, 12, 5, 14, 0, tzinfo=LOCAL_ZONE)
        self.c.history.clock = lambda: self.fixed_now

    def tearDown(self):
        self.c.timer.stop()
        for fn in (self.c.shutdown_audio, self.c.summary_service.shutdown):
            try:
                APP.aboutToQuit.disconnect(fn)
            except (RuntimeError, TypeError):
                pass
        self.c.shutdown_vision()
        self.c.shutdown_chat()
        self.c.shutdown_audio()
        self.c.shutdown_music()
        self.c.summary_service.shutdown()
        for timer in (
            self.c.pet.canvas._animation,
            self.c.pet.canvas._click_timer,
            self.c.pet._bubble_timer,
            self.c.pet._mood_timer,
            self.c.pet._screen_timer,
        ):
            timer.stop()
        for widget in (self.c.quick_chat, self.c.quick_todo, self.c.chat_panel, self.c.panel, self.c.pet):
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        APP.processEvents()
        self.temp.cleanup()

    def test_offline_chat_handles_commands_plans_and_empathy_without_api_key(self):
        self.c.show_quick_chat()
        panel = self.c.chat_panel
        qc = self.c.quick_chat
        self.assertFalse(panel.has_model_ready())
        self.assertTrue(qc.key_banner.isVisible())
        self.assertIn('离线陪伴', panel.model_badge.text())

        # 1. Relative reminder without API key
        self.assertTrue(panel.send_text('30分钟后提醒我喝水', from_quick=True))
        items = self.c.schedule.items(status='open')
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['title'], '喝水')
        self.assertIn('14:30', schedule_display(items[0]['start_at']))

        # 2. Repeating reminder without API key
        self.assertTrue(panel.send_text('每天早上8点提醒我背单词', from_quick=True))
        daily = [i for i in self.c.schedule.items(status='open') if i['title'] == '背单词']
        self.assertEqual(len(daily), 1)
        self.assertEqual(daily[0]['repeat_rule'], 'daily')

        # 3. Nickname change + empathetic chat uses new nickname & offers action chip
        self.assertTrue(panel.send_text('以后叫我小K', from_quick=True))
        self.assertEqual(self.c.persona.user_name, '小K')
        self.assertTrue(panel.send_text('我好累呀学不动了', from_quick=True))
        last_answer = panel.chats.turns(panel.conversation_id)[-1]['answer']
        self.assertIn('小K', last_answer)
        self.assertIn('start_focus', last_answer)

        # 4. Offline task breakdown populates editable steps table
        self.c.panel.task.setText('复习线性代数第三章')
        self.assertTrue(panel.send_text('请拆分当前任务', purpose='plan', from_quick=False))
        self.assertEqual(panel.steps.rowCount(), 3)

        # 5. Start focus directly via offline command
        self.assertTrue(panel.send_text('开始专注20分钟 刷线性代数题', from_quick=True))
        self.assertEqual(self.c.session.status.value, 'running')
        self.assertEqual(self.c.session.task, '刷线性代数题')
        self.assertEqual(self.c.session.duration, 1200)

        # 6. Progress query summarizes live focus
        self.assertTrue(panel.send_text('今天学了多久', from_quick=True))
        self.assertIn('刷线性代数题', panel.chats.turns(panel.conversation_id)[-1]['answer'])

    def test_offline_progress_matches_completed_minutes_on_panel(self):
        self.store.record(25 * 60 + 59, True)
        self.c.refresh()
        self.assertIn('已专注 25 分钟 · 完成 1 轮', self.c.panel.summary.text())

        self.c.show_quick_chat()
        panel = self.c.chat_panel
        self.assertTrue(panel.send_text('今天学了多久', from_quick=True))
        answer = panel.chats.turns(panel.conversation_id)[-1]['answer']
        self.assertIn('完成 1 轮专注，累计约 25 分钟', answer)

    def test_offline_progress_counts_live_time_once_between_checkpoints(self):
        self.c.session.clock = lambda: self.fixed_now.timestamp()
        self.c.session.wall_clock = lambda: self.fixed_now
        self.c.begin()
        self.fixed_now += timedelta(seconds=115)
        self.c.checkpoint_round(force=True)
        self.fixed_now += timedelta(seconds=6)
        self.c.refresh()
        self.assertIn('已专注 2 分钟 · 完成 0 轮', self.c.panel.summary.text())

        answer = self.c.respond_offline_chat('今天学了多久')['answer']
        self.assertIn('完成 0 轮专注，累计约 2 分钟', answer)
        self.assertEqual(self.store.today()['seconds'], 115)

    def test_switching_to_local_ollama_works_without_key_and_hides_banner(self):
        self.c.show_quick_chat()
        panel = self.c.chat_panel
        qc = self.c.quick_chat
        with local_model() as (server, base):
            panel.base_edit.setText(base)
            panel.model_edit.setCurrentText('qwen2.5:3b')
            self.assertTrue(panel.save_config())
            self.assertTrue(panel.has_model_ready())
            self.assertIn('本地离线模型', panel.model_badge.text())
            qc.sync_from_panel()
            self.assertFalse(qc.key_banner.isVisible())

            # Test connection & chat streaming work with NO API key saved
            self.assertTrue(panel.test_connection())
            wait_until(lambda: not panel.client.busy)
            self.assertIn('成功', panel.status.text())

            self.assertTrue(panel.send_text('解释一下牛顿第二定律', from_quick=True))
            wait_until(lambda: not panel.client.busy)
            self.assertIn(ANSWER, qc.transcript.toPlainText())


if __name__ == '__main__':
    unittest.main()

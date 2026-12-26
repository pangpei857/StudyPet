"""Step 3 tests: persistent user profile, adaptive speaking style, and silent memory extraction."""
from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest

from PySide6.QtCore import QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from study_pet.chat_fixture import local_model
from study_pet.history import LOCAL_ZONE
from study_pet.long_term_memory import LongTermMemory
from study_pet.memory_extractor import has_memory_cue
from study_pet.persona_profile import PersonaProfile, parse_local_style_command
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
        raise AssertionError('Timed out waiting for async completion')


class Step3CoreTests(unittest.TestCase):
    def test_persona_persistence_conflict_merge_and_pet_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = PersonaProfile(directory)
            self.assertFalse(profile.is_customized())
            changes = profile.apply_updates({
                'user_name': '阿伟',
                'style_preset': 'playful',
                'verbosity': 'short',
                'emoji_level': 'none',
                'add_tone_notes': ['先给结论再解释', '别太官方'],
                'add_facts': ['平时写 Python', '爱喝美式不加糖'],
                'add_avoids': ['不要长篇鸡汤'],
            })
            self.assertTrue(changes)
            self.assertTrue(profile.is_customized())

            # Reload from disk and verify conflict replacement
            reloaded = PersonaProfile(directory)
            self.assertEqual(reloaded.user_name, '阿伟')
            self.assertEqual(reloaded.style_preset, 'playful')
            self.assertEqual(reloaded.verbosity, 'short')
            reloaded.apply_updates({
                'verbosity': 'detailed',
                'remove_facts': ['美式不加糖'],
                'add_facts': ['最近改喝热拿铁'],
            })
            prompt = reloaded.prompt_block()
            self.assertIn('阿伟', prompt)
            self.assertIn('轻松幽默', prompt)
            self.assertIn('详细展开', prompt)
            self.assertIn('热拿铁', prompt)
            self.assertNotIn('美式不加糖', prompt)
            self.assertIn('阿伟', reloaded.pet_line('encourage'))
            self.assertIn('下班', reloaded.pet_line('encourage'))

            # Reset style keeps user_name and user_facts
            reloaded.reset_style()
            self.assertEqual(reloaded.style_preset, 'playful')
            self.assertEqual(reloaded.user_name, '阿伟')
            self.assertIn('最近改喝热拿铁', reloaded.data['user_facts'])

    def test_long_term_memory_supersede_removes_conflicting_preference(self):
        with tempfile.TemporaryDirectory() as directory:
            mem = LongTermMemory(directory)
            mem.remember('preference', '回复详细展开讲原理')
            mem.supersede('preference', '详细展开', '回复简短直接先给结论')
            prefs = [p['content'] for p in mem.items('preference', 'active')]
            self.assertEqual(prefs, ['回复简短直接先给结论'])

    def test_local_style_command_and_memory_cue_detection(self):
        parsed = parse_local_style_command('以后叫我阿伟，说话幽默简短点，不要用emoji')
        self.assertEqual(parsed['user_name'], '阿伟')
        self.assertEqual(parsed['style_preset'], 'playful')
        self.assertEqual(parsed['verbosity'], 'short')
        self.assertEqual(parsed['emoji_level'], 'none')
        self.assertIsNone(parse_local_style_command('半小时后叫我喝水'))
        self.assertTrue(has_memory_cue('我平时主要写 Python，下午爱喝美式'))
        self.assertFalse(has_memory_cue('好的'))


class Step3IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='momo-step3-')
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
        self.c.memory_extractor.debounce_ms = 0
        panel.base_edit.setText(base)
        panel.key_edit.setText('test-key')
        self.assertTrue(panel.save_config())
        return panel

    def test_update_persona_tool_applies_immediately_and_supports_undo(self):
        with local_model() as (server, base):
            panel = self.configure_chat(base)
            server.tool_plan = [
                {
                    'tool_calls': [{
                        'id': 'p1',
                        'name': 'update_persona',
                        'arguments': {
                            'user_name': '阿伟',
                            'style_preset': 'concise',
                            'verbosity': 'short',
                            'add_tone_notes': ['先给结论'],
                        },
                    }],
                },
                {'content': '收到，阿伟。以后有事直说，绝不废话。'},
            ]
            self.assertTrue(panel.send_text('以后叫我阿伟，说话干脆简短点，先给结论', from_quick=True))
            wait_until(lambda: not panel.client.busy)

            # Round 2 already received the updated persona in system prompt!
            self.assertEqual(len(server.requests), 2)
            self.assertIn('阿伟', server.requests[1]['messages'][0]['content'])
            self.assertIn('干脆高效', server.requests[1]['messages'][0]['content'])
            self.assertEqual(self.c.persona.user_name, '阿伟')
            self.assertEqual(self.c.persona.style_preset, 'concise')

            # Pet bubble also adapts immediately
            self.c.perform_action('encourage')
            self.assertIn('阿伟', self.c.pet.bubble.raw_text)

            # Undo restores original persona cleanly
            _, receipts = panel.latest_receipts()
            self.assertEqual(len(receipts), 1)
            self.assertTrue(panel.undo_receipt(receipts[0]))
            self.assertEqual(self.c.persona.user_name, '')
            self.assertEqual(self.c.persona.style_preset, 'playful')

    def test_silent_background_extractor_learns_facts_style_and_undoes(self):
        with local_model() as (server, base):
            panel = self.configure_chat(base)
            extraction_json = json.dumps({
                'user_name': '小K',
                'style_preset': 'playful',
                'verbosity': 'short',
                'emoji_level': None,
                'add_tone_notes': ['像工位同事一样吐槽'],
                'remove_tone_notes': [],
                'add_facts': ['平时写 Python 做多模态课题', '下午容易犯困爱喝美式不加糖'],
                'remove_facts': [],
                'add_avoids': ['不要说教'],
                'remove_avoids': [],
                'add_memories': [{'kind': 'preference', 'content': '喜欢简短轻松的工位交流', 'replaces': ''}],
            }, ensure_ascii=False)
            server.tool_plan = [
                {'content': '明白啦，写 Python 搞多模态确实烧脑，下午困了来杯冰美式挺提神！'},
                {'content': extraction_json},
                {'content': '小K，来杯不加糖的冰美式顶一下吧～'},
            ]

            self.assertTrue(panel.send_text('我平时写 Python 做多模态，下午爱喝美式不加糖，叫我小K就行', from_quick=True))
            wait_until(lambda: not panel.client.busy and not self.c.memory_extractor.busy)

            self.assertEqual(self.c.persona.user_name, '小K')
            self.assertEqual(self.c.persona.style_preset, 'playful')
            self.assertIn('下午容易犯困爱喝美式不加糖', self.c.persona.data['user_facts'])
            _, receipts = panel.latest_receipts()
            self.assertEqual(len(receipts), 1)
            self.assertIn('已自动学习', receipts[0]['label'])

            # Next turn with ZERO keyword overlap still gets user facts & persona!
            self.assertTrue(panel.send_text('下午有点困喝点啥', from_quick=True))
            wait_until(lambda: not panel.client.busy)
            system_msg = server.requests[-1]['messages'][0]['content']
            self.assertIn('小K', system_msg)
            self.assertIn('美式不加糖', system_msg)

            # Undo reverts both persona & auto-added long-term memory
            self.assertTrue(panel.undo_receipt(receipts[0]))
            self.assertEqual(self.c.persona.user_name, '')
            self.assertEqual(self.c.persona.data['user_facts'], [])
            self.assertEqual(self.c.long_memory.items('preference'), [])

    def test_auto_learn_opt_out_skips_background_extraction(self):
        with local_model() as (server, base):
            panel = self.configure_chat(base)
            self.c.persona.set_auto_learn(False)
            server.tool_plan = [{'content': '好呀，明白！'}]
            self.assertTrue(panel.send_text('我平时喜欢喝乌龙茶，叫我阿明', from_quick=True))
            wait_until(lambda: not panel.client.busy)
            self.assertFalse(self.c.memory_extractor.busy)
            self.assertEqual(len(server.requests), 1)
            self.assertEqual(self.c.persona.user_name, '')

    def test_memory_panel_edits_persona_and_offline_style_updates_profile(self):
        # Offline style preference also updates PersonaProfile
        self.c.show_quick_chat()
        self.c.quick_chat.composer.setPlainText('以后叫我阿伟，说话幽默一点')
        self.assertTrue(self.c.quick_chat.submit())
        self.assertEqual(self.c.persona.user_name, '阿伟')
        self.assertEqual(self.c.persona.style_preset, 'playful')

        # MemoryPanel UI reflects and edits PersonaProfile
        self.c.show_memory()
        mp = self.c.memory_panel
        self.assertEqual(mp.name_edit.text(), '阿伟')
        mp.name_edit.setText('大卫')
        mp.facts_edit.setText('做视觉算法；晚上效率高')
        mp.save_persona()
        self.assertEqual(self.c.persona.user_name, '大卫')
        self.assertEqual(self.c.persona.data['user_facts'], ['做视觉算法', '晚上效率高'])
        mp.reset_style()
        self.assertEqual(self.c.persona.style_preset, 'playful')
        self.assertEqual(self.c.persona.user_name, '大卫')


if __name__ == '__main__':
    unittest.main()

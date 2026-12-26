"""Local end-to-end checks for the study companion's new support features."""

from datetime import datetime, timedelta
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, PropertyMock, patch
import wave

import numpy as np

from PySide6.QtCore import QEvent, QObject, Signal
from PySide6.QtWidgets import QApplication, QMessageBox

from study_pet.audio_sensing import SighCandidate
from study_pet.history import LOCAL_ZONE
from study_pet.perception import FeedbackEvent
from study_pet.storage import Store
from study_pet.ui import Companion, STYLE


APP = QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False)
APP.setStyleSheet(STYLE)


class FakeAudioSensing(QObject):
    candidate = Signal(object)
    status_changed = Signal(str)

    def __init__(self, parent, *, personal_sigh=None, microphone=''):
        super().__init__(parent)
        self.microphone = microphone
        self.personal_sigh = personal_sigh
        self.update = Mock()
        self.shutdown = Mock()


class FakeSpeech(QObject):
    state_changed = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.busy = False
        self.shutdown = Mock()

    def change_state(self, busy):
        self.busy = busy
        self.state_changed.emit('speaking' if busy else 'idle')


class CompanionFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='momo-companion-features-')
        self.now = 1000.0
        self.wall = datetime(2026, 11, 19, 10, tzinfo=LOCAL_ZONE)
        self.c = Companion(Store(Path(self.temp.name)), tray_enabled=False, music_autostart=False)
        self.c.timer.stop()
        self.c.session.clock = lambda: self.now
        self.c.session.wall_clock = lambda: self.wall
        self.c.history.clock = lambda: self.wall
        self.c.memory.clock = lambda: self.wall
        self.c.reminder_gate.clock = lambda: self.now
        self.c.panel.duration.setValue(5)
        self.c.panel.task.setText('完成基础逻辑题')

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
        for timer in (c.pet.canvas._animation, c.pet.canvas._click_timer,
                      c.pet._bubble_timer, c.pet._mood_timer, c.pet._screen_timer):
            timer.stop()
        for widget in (c.companion_settings, c.camera_panel, c.history_panel, c.chat_panel, c.panel, c.pet):
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        APP.processEvents()
        self.temp.cleanup()

    def advance(self, seconds=1):
        for _ in range(seconds):
            self.now += 1
            self.wall += timedelta(seconds=1)
            self.c.on_tick()

    def test_audio_categories_are_independent_and_disable_capture_together(self):
        c = self.c
        with patch('study_pet.audio_sensing.AudioSensing', FakeAudioSensing):
            c.set_audio_sensing(True)
            c.begin()
            c.implicit_cues.observe('cough', self.now)
            c.set_cue_enabled('audio_laughter_enabled', False)
            self.assertIn('咳嗽', c.implicit_cues.prompt(self.now))
            self.assertTrue(c.audio_sensing.update.call_args.kwargs['enabled'])
            c.set_cue_enabled('audio_sigh_enabled', False)
            c.set_cue_enabled('audio_sneeze_cough_enabled', False)
            self.assertFalse(c.audio_sensing.update.call_args.kwargs['enabled'])
            self.assertFalse(c.implicit_cues.prompt(self.now))

    def test_meeting_before_start_suppresses_completion_and_keeps_report(self):
        from study_pet.activity_sensing import ActivitySample
        c = self.c
        c.activity_sampler = lambda ts: ActivitySample(ts, 'neutral', 'meeting', 10, True)
        c.set_activity_sensing(True)
        c.panel.duration.setValue(1)
        c.pet.dismiss_bubble()
        c.begin()
        self.assertIsNone(c.route_vision_event(FeedbackEvent('care', '关怀', 'care')))
        self.now += 60
        c.on_tick()
        self.assertFalse(c.pet.bubble.isVisible())
        self.assertIsNone(c.session_card)
        self.assertEqual(len(list(c.summary_service.output_dir.rglob('*.md'))), 1)

    def test_queued_after_chat_rechecks_at_breakpoint(self):
        from study_pet.activity_sensing import ActivitySample
        c = self.c
        c.activity_sampler = lambda ts: ActivitySample(ts, 'neutral', 'b', 5)
        c.set_activity_sensing(True)
        c.begin()
        c._last_chat_session_id, c._last_chat_sent_at = c.session.round_id, self.now
        self.assertIsNone(c.route_vision_event(FeedbackEvent('care', '关怀', 'care')))
        self.advance(29)
        self.assertFalse(c.history.reminders())
        self.advance()
        self.assertEqual(len(c.history.reminders()), 1)

    def test_opt_in_research_followup_and_ignore_are_linked_without_text(self):
        import json
        c = self.c
        c.set_research(True)
        c.memory.set_enabled(True)
        c.begin()
        event_id = c.route_vision_event(FeedbackEvent('phone', 'PRIVATE prompt', 'remind'))
        self.assertTrue(event_id)
        self.advance(60)
        data = c.research.path.read_text(encoding='utf8')
        self.assertNotIn('PRIVATE', data)
        self.assertNotIn(c.session.task, data)
        rows = [json.loads(line) for line in data.splitlines()]
        feedback = [r['feedback'] for r in rows if r['event_id'] == event_id]
        self.assertIn('ignored_timeout', [row['code'] for row in feedback])
        self.assertTrue(feedback[-1]['focused_60s'])
        self.assertFalse(feedback[-1]['chatted_60s'])
        self.assertEqual(c.memory.recent()[0].response, 'ignored_timeout')
        c.set_research(False)
        self.advance()
        self.assertEqual(c.research.path.read_text(encoding='utf8'), data)

    def test_defer_in_meeting_then_release_and_switch_to_silent(self):
        from study_pet.activity_sensing import ActivitySample
        c = self.c
        c.begin()
        c.activity_sampler = lambda ts: ActivitySample(ts, 'neutral', 'a', 6, True)
        c.set_activity_sensing(True)
        c.set_research(True)
        c.memory.set_enabled(True)
        event = FeedbackEvent('phone', '是否在查资料？', 'remind')
        self.assertIsNone(c.route_vision_event(event))
        self.assertIn('phone', c.thoughts.pending)
        self.advance(4)
        self.assertEqual(c.history.reminders(), [])
        c.activity_sampler = lambda ts: ActivitySample(ts, 'neutral', 'b', 5)
        self.advance()
        reminder, = c.history.reminders()
        self.assertTrue(c.respond_to_reminder(reminder['id'], 'downgrade_silent'))
        self.assertFalse(c.pet.bubble.isVisible())
        self.assertEqual(c.memory.preferences(c.learning_mode())['phone'].delivery_tier, 'ambient_only')
        self.assertNotIn('查资料', c.research.path.read_text(encoding='utf8'))
        c.set_delivery('phone', 'bubble')
        self.assertEqual(c.delivery_tier('phone'), ('bubble', 1.))

    def test_nvv_ambient_then_breakpoint_and_positive_suppression(self):
        from study_pet.audio_sensing import AudioCueEvent
        from study_pet.activity_sensing import ActivitySummary
        from study_pet.vision_behavior import VisualCueSnapshot
        c = self.c
        c.begin()
        c.pet.dismiss_bubble()
        c.audio_enabled = c.activity_enabled = True
        c.activity_tracker.latest = ActivitySummary(self.now, actively_typing=True)
        c.receive_sigh(AudioCueEvent('sneeze', self.now, .88))
        self.assertEqual(c.pet.canvas.offering, 'offer_tissue')
        self.assertFalse(c.pet.bubble.isVisible())
        self.now += 5
        c.activity_tracker.latest = ActivitySummary(self.now, natural_breakpoint=True)
        c.drain_thoughts()
        self.assertEqual(c.pet.bubble.reminder_kind, 'sneeze')
        c.receive_visual_cues(VisualCueSnapshot(self.now, valid_face=True, smile_score=.8, smile_seconds=.6))
        c.receive_sigh(AudioCueEvent('laughter', self.now, .9))
        self.assertIn('笑声', c.chat_context()['implicit_cues'])
        c.coach.configure(global_cooldown_seconds=0)
        self.assertIsNone(c.route_vision_event(FeedbackEvent('care','提醒','care')))
        self.assertEqual(len(c.history.reminders()), 1)
        c.set_cue_enabled('audio_laughter_enabled',False)
        self.assertFalse(c.store.get('audio_laughter_enabled'))
        self.assertNotIn('笑声',c.chat_context()['implicit_cues'])
        self.assertIn('喷嚏',c.chat_context()['implicit_cues'])
        c.audio_enabled = False

    def test_cough_pair_expires_before_late_breakpoint(self):
        from study_pet.audio_sensing import AudioCueEvent
        from study_pet.activity_sensing import ActivitySummary
        c = self.c
        c.begin()
        c.audio_enabled = c.activity_enabled = True
        c.receive_sigh(AudioCueEvent('cough',self.now,.9))
        self.assertNotIn('cough', c.thoughts.pending)
        self.now += 20
        c.receive_sigh(AudioCueEvent('cough',self.now,.9))
        self.assertEqual(c.pet.canvas.offering, 'offer_water')
        self.now += 21
        c.activity_tracker.latest = ActivitySummary(self.now, natural_breakpoint=True)
        c.drain_thoughts()
        self.assertEqual(c.history.reminders(), [])
        c.audio_enabled = False

    def test_card_threshold_and_completion(self):
        self.c.begin()
        self.now+=119
        self.c.stop()
        self.assertIsNone(self.c.session_card)
        self.c.begin()
        self.now+=120
        self.c.stop()
        self.assertIsNotNone(self.c.session_card)
        self.c.session_card.skip.click()
        self.assertIsNone(self.c.session_card)
        self.c.panel.duration.setValue(1)
        self.c.begin()
        self.now+=60
        self.c.on_tick()
        self.assertIsNotNone(self.c.session_card)
        self.c.session_card.skip.click()

    def test_presets_and_rules_are_effective_immediately(self):
        from study_pet.activity_sensing import ActivitySummary
        c=self.c
        c.show_companion_settings()
        for preset,mode,style in [('quiet','quiet','calm'),('coach','balanced','playful'),
                                  ('buddy','supportive','playful'),('efficiency','balanced','concise')]:
            c.set_role_preset(preset)
            self.assertEqual((c.care_mode,c.persona.style_preset),(mode,style))
            self.assertEqual(c.store.get('role_preset'),preset)
        c.begin()
        c.activity_enabled=True
        c.activity_tracker.latest=ActivitySummary(self.now,actively_typing=True)
        c.route_vision_event(FeedbackEvent('phone','提醒','care'))
        self.assertFalse(c.thoughts.pending)
        c.set_role_preset('coach')
        c.route_vision_event(FeedbackEvent('phone','提醒','care'))
        self.assertIn('phone',c.thoughts.pending)
        c.select_privacy('ollama')
        panel=c.ensure_chat_panel()
        self.assertTrue(panel.has_model_ready())
        self.assertEqual(panel.config.base_url,'http://127.0.0.1:11434/v1')
        c.select_privacy('rules')
        self.assertFalse(panel.has_model_ready())
        with patch.object(panel.client,'start') as start:
            panel.send_text('你好', from_quick=True)
            start.assert_not_called()
        self.assertFalse(c.summary_service.request_ai('session',c.session.round_id,consent=True))
        self.assertFalse(c.memory_extractor.observe_turn('turn','请记住我叫小K','收到'))
        c.select_privacy('deepseek')
        self.assertEqual(panel.config.base_url,'https://api.deepseek.com')

    def test_water_never_interrupts_typing_or_meeting(self):
        from study_pet.activity_sensing import ActivitySummary
        c=self.c
        c.begin()
        c.pet.dismiss_bubble()
        c.activity_enabled=True
        c.activity_tracker.latest=ActivitySummary(self.now,actively_typing=True)
        c.hydration.elapsed=45*60
        c.update_water()
        self.assertFalse(c.pet.bubble.isVisible())
        self.assertEqual(c.pet.canvas.offering,'offer_water')
        self.assertIn('hydrate',c.thoughts.pending)
        self.now+=4
        c.activity_tracker.latest=ActivitySummary(self.now,in_meeting=True,natural_breakpoint=True)
        c.drain_thoughts()
        self.assertEqual(c.history.reminders(),[])
        c.activity_tracker.latest=ActivitySummary(self.now,natural_breakpoint=True)
        c.drain_thoughts()
        self.assertEqual(c.pet.bubble.reminder_kind,'hydrate')

    def test_new_profile_defaults_to_active_support(self):
        self.assertEqual(self.c.care_mode, 'supportive')

    def test_quiet_away_and_chat_leave_due_support_available_for_recheck(self):
        c = self.c
        c.coach.configure(interval_minutes=1)
        c.set_care_mode('quiet')
        self.assertEqual(c.store.get('companion_mode'), 'quiet')
        c.begin()
        self.advance(60)
        self.assertEqual(c.history.reminders(), [])
        self.assertEqual(c.coach.streak_seconds, 60)

        # Initialize the real camera UI with device discovery stubbed out.
        with patch('study_pet.camera.VisionController.refresh_devices'):
            c.show_camera()
        c.vision_controller.state = 'running'
        c.receive_presence({'state': 'away'})
        c.set_care_mode('balanced')
        self.assertIsNone(c.update_coach())
        self.assertIsNone(c.route_vision_event(FeedbackEvent('care', '要不要歇一下？', 'care')))
        self.assertEqual(c.history.reminders(), [])

        c.receive_presence({'state': 'present'})
        c.show_chat()
        with patch.object(c.chat_panel, 'isActiveWindow', return_value=True):
            self.assertIsNone(c.update_coach())
            self.assertEqual(c.history.reminders(), [])
        with (patch.object(c.chat_panel, 'isActiveWindow', return_value=False),
              patch.object(type(c.chat_panel.client), 'busy', new_callable=PropertyMock, return_value=True)):
            self.assertIsNone(c.update_coach())
            self.assertEqual(c.history.reminders(), [])
        c.chat_panel.hide()
        self.assertEqual(c.update_coach().kind, 'break_due')
        event, = c.history.reminders()
        self.assertEqual((event['source'], event['session_id']), ('coach', c.session.round_id))

    def test_real_feedback_changes_later_rounds_without_learning_from_samples(self):
        c = self.c
        c.coach.configure(global_cooldown_seconds=0, kind_cooldown_seconds=0)
        self.assertTrue(c.memory.set_enabled(True))
        sample = c.send_sample('care')
        self.assertTrue(c.respond_to_reminder(sample, 'thinking'))
        self.assertEqual(c.memory.recent(), [])

        rounds = set()
        care = FeedbackEvent('care', '要不要一起拆解下一步？', 'care')
        for _ in range(3):
            c.begin()
            rounds.add(c.session.round_id)
            identifier = c.route_vision_event(care)
            self.assertIsNotNone(identifier)
            self.assertTrue(c.respond_to_reminder(identifier, 'thinking'))
            c.stop()

        self.assertEqual({event.session_id for event in c.memory.recent()}, rounds)
        self.assertTrue(c.memory.preferences(c.learning_mode())['care'].reduce_interruptions)
        c.begin()
        self.assertIsNone(c.route_vision_event(care))
        self.assertIsNotNone(c.route_vision_event(FeedbackEvent('phone', '正在查资料吗？', 'remind')))
        self.assertTrue(c.memory.set_enabled(False))
        self.assertIsNotNone(c.route_vision_event(care))

    def test_audio_candidates_are_only_used_while_studying_and_speech_is_idle(self):
        c = self.c
        c.set_care_mode('supportive')
        c.update_audio()
        self.assertIsNone(c.audio_sensing)
        with (patch('study_pet.audio_sensing.AudioSensing', FakeAudioSensing),
              patch('study_pet.speech.LocalSpeech', FakeSpeech),
              patch('study_pet.ui.time', SimpleNamespace(monotonic=lambda: self.now))):
            c.set_audio_sensing(True)
            audio = c.audio_sensing
            speech = c.speech_service()
            audio.update.assert_called_with(enabled=True, studying=False, inhibited=False)
            audio.candidate.emit(SighCandidate(self.now, .8))
            self.assertEqual(c.history.reminders(), [])

            c.begin()
            self.advance()
            audio.update.assert_called_with(enabled=True, studying=True, inhibited=False)
            c.toggle()
            self.advance()
            audio.update.assert_called_with(enabled=True, studying=False, inhibited=False)
            audio.candidate.emit(SighCandidate(self.now, .8))
            self.assertEqual(c.history.reminders(), [])

            c.toggle()
            speech.change_state(True)
            audio.update.assert_called_with(enabled=True, studying=True, inhibited=True)
            audio.candidate.emit(SighCandidate(self.now, .8))
            self.assertEqual(c.history.reminders(), [])
            speech.change_state(False)
            audio.update.assert_called_with(enabled=True, studying=True, inhibited=True)
            audio.candidate.emit(SighCandidate(self.now, .8))
            self.assertEqual(c.history.reminders(), [])
            self.advance()
            audio.update.assert_called_with(enabled=True, studying=True, inhibited=False)
            audio.candidate.emit(SighCandidate(self.now, .8))
            event, = c.history.reminders()
            self.assertEqual((event['kind'], event['source'], event['session_id']),
                             ('sigh', 'audio', c.session.round_id))

            c.set_audio_sensing(False)
            audio.update.assert_called_with(enabled=False, studying=True, inhibited=False)

    def test_microphone_and_companion_setting_share_one_switch(self):
        c = self.c
        c.show_companion_settings()
        with (patch('study_pet.audio_sensing.AudioSensing', FakeAudioSensing),
              patch('study_pet.ui.QMessageBox.question', return_value=QMessageBox.StandardButton.No)):
            c.panel.microphone.click()
        self.assertFalse(c.audio_enabled)
        self.assertFalse(c.panel.microphone.isChecked())
        self.assertFalse(c.companion_settings.audio.isChecked())

        with patch('study_pet.ui.QMessageBox.question', return_value=QMessageBox.StandardButton.Yes):
            c.companion_settings.audio.click()
        self.assertTrue(c.audio_enabled)
        self.assertTrue(c.panel.microphone.isChecked())
        self.assertTrue(c.store.get('audio_sensing'))
        self.assertTrue(c.store.get('audio_consent_seen'))

        c.panel.microphone.click()
        self.assertFalse(c.audio_enabled)
        self.assertFalse(c.companion_settings.audio.isChecked())
        self.assertFalse(c.store.get('audio_sensing'))

    def test_companion_setting_imports_personal_sigh_for_audio_worker(self):
        path = Path(self.temp.name) / 'sigh.wav'
        seconds = np.arange(32000) / 16000
        samples = (np.sin(2 * np.pi * 240 * seconds) * 0.12 * 32767).astype('<i2')
        with wave.open(str(path), 'wb') as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(samples.tobytes())
        self.c.show_companion_settings()
        with (patch('study_pet.ui.QFileDialog.getOpenFileName', return_value=(str(path), '')),
              patch('study_pet.audio_sensing.AudioSensing', FakeAudioSensing)):
            self.c.companion_settings.personal_sigh_button.click()
            self.c.set_audio_sensing(True)
        self.assertEqual(len(self.c.personal_sigh.templates), 1)
        self.assertIs(self.c.audio_sensing.personal_sigh, self.c.personal_sigh)
        self.assertTrue((Path(self.temp.name) / 'personal_sigh.json').exists())


if __name__ == '__main__':
    unittest.main()

"""Unit and end-to-end integration tests for confusion and distraction detection."""
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from study_pet.activity_sensing import (
    ActivitySample,
    ActivitySummary,
    DesktopActivityTracker,
    classify_window,
    probe_desktop_activity,
)
from study_pet.history import LOCAL_ZONE
from study_pet.perception import Box, FaceFeatures, Observation, VisionSettings
from study_pet.state_estimator import MultimodalStateEstimator
from study_pet.storage import Store
from study_pet.ui import Companion, STYLE
from study_pet.vision_behavior import VisualCueSnapshot, VisualCueTracker

APP = QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False)
APP.setStyleSheet(STYLE)

FACE = Box(0.35, 0.15, 0.62, 0.48)
PHONE = Box(0.42, 0.52, 0.58, 0.82, 0.92)


def make_obs(
    t: float,
    *,
    blendshapes: dict[str, float] | None = None,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    hand_points: tuple[tuple[float, float], ...] | None = None,
    phone: bool = False,
) -> Observation:
    bs = {'browDownLeft': 0.1, 'browDownRight': 0.1, **(blendshapes or {})}
    feature = FaceFeatures(
        FACE,
        tuple(bs.items()),
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        quality_ok=True,
        brow_geometry=0.28,
    )
    return Observation(
        timestamp=t,
        phones=(PHONE,) if phone else (),
        hands=(hand_points,) if hand_points else (),
        faces=(FACE,),
        brow_score=feature.brow_score,
        eyes_down=feature.eyes_down,
        face_features=(feature,),
        primary_face=0,
        primary_id=1,
        face_state='single',
        phone_fresh=True,
    )


class DesktopActivityTests(unittest.TestCase):
    def test_window_classification_distinguishes_courses_from_entertainment(self):
        self.assertEqual(classify_window('Code.exe', 'main.py - Visual Studio Code'), 'study')
        self.assertEqual(classify_window('SumatraPDF.exe', '随机过程及应用.pdf'), 'study')
        self.assertEqual(classify_window('WeChat.exe', '微信'), 'entertainment')
        self.assertEqual(classify_window('msedge.exe', '哔哩哔哩 (゜-゜)つロ 干杯~-bilibili'), 'entertainment')
        # Online course on Bilibili / YouTube must be classified as study, not entertainment.
        self.assertEqual(classify_window('msedge.exe', '随机过程公开课 第4讲 - 哔哩哔哩'), 'study')
        self.assertEqual(classify_window('chrome.exe', 'CS229 Machine Learning Lecture 3 - YouTube'), 'study')
        self.assertEqual(classify_window('python.exe', '猫咪 · 学习面板', is_self=True), 'companion')

    def test_task_and_user_rules_override_generic_window_labels(self):
        self.assertEqual(classify_window('chrome.exe', '随机过程 第三讲 - 哔哩哔哩',
                                         goal='学习随机过程'), 'study')
        self.assertEqual(classify_window('WeChat.exe', '课程讨论群',
                                         allow_rules=('wechat.exe',)), 'study')
        self.assertEqual(classify_window('chrome.exe', '资料整理',
                                         distraction_rules=('资料整理',)), 'entertainment')
        self.assertEqual(classify_window('chrome.exe', '资料整理',
                                         allow_rules=('资料整理',),
                                         distraction_rules=('资料整理',)), 'study')
        self.assertEqual(classify_window('chrome.exe', '未分类页面'), 'neutral')

    def test_unknown_window_does_not_become_stagnation_evidence(self):
        tracker = DesktopActivityTracker()
        for sec in range(75):
            summary = tracker.update(ActivitySample(float(sec), 'neutral', 'one_window', 30.0))
        self.assertEqual(summary.study_stagnation_seconds, 0.0)
        estimator = MultimodalStateEstimator()
        estimate = estimator.evaluate(74.0, focus_active=True, activity=summary)
        self.assertIsNone(estimate.feedback_event)

    def test_live_windows_probe_returns_privacy_safe_sample(self):
        sample = probe_desktop_activity(10.0)
        self.assertEqual(sample.timestamp, 10.0)
        self.assertIn(sample.category, {'study', 'entertainment', 'companion', 'neutral', 'unknown'})
        self.assertGreaterEqual(sample.idle_seconds, 0.0)
        self.assertFalse(hasattr(sample, 'title'))

    def test_tracker_measures_stagnation_ping_pong_and_entertainment_dwell(self):
        tracker = DesktopActivityTracker()
        # 1) Entertainment dwell and recovery
        for sec in range(28):
            summary = tracker.update(ActivitySample(float(sec), 'entertainment', 'tok_bili', 12.0))
        self.assertAlmostEqual(summary.entertainment_seconds, 27.0)
        for sec in range(28, 32):
            summary = tracker.update(ActivitySample(float(sec), 'study', 'tok_ide', 0.5))
        self.assertEqual(summary.entertainment_seconds, 0.0)
        self.assertTrue(summary.actively_typing)

        # 2) Study stagnation when idle on the same study window
        for sec in range(32, 82):
            summary = tracker.update(ActivitySample(float(sec), 'study', 'tok_ide', float(sec - 30)))
        self.assertGreaterEqual(summary.study_stagnation_seconds, 40.0)
        self.assertFalse(summary.actively_typing)

        # 3) Reference ping-pong (problem <-> docs) vs sleep gap reset
        tracker.reset()
        seq = ['problem', 'docs', 'problem', 'docs', 'problem']
        for idx, tok in enumerate(seq):
            summary = tracker.update(ActivitySample(100.0 + idx * 2.0, 'study', tok, 6.0))
        self.assertEqual(summary.ping_pong_count_60s, 3)
        self.assertEqual(summary.switch_count_60s, 4)

        # Sleep gap (>5s) clears continuous counters without bridging downtime
        after_gap = tracker.update(ActivitySample(200.0, 'entertainment', 'tok_ent', 50.0))
        self.assertEqual(after_gap.entertainment_seconds, 0.0)


class VisualCueTests(unittest.TestCase):
    def test_composite_expression_and_hand_near_face_exclude_phone_holding(self):
        calm = make_obs(0.0)
        puzzled = make_obs(
            0.5,
            blendshapes={
                'browDownLeft': 0.45,
                'browDownRight': 0.45,
                'browInnerUp': 0.55,
                'eyeSquintLeft': 0.4,
                'eyeSquintRight': 0.4,
                'mouthPressLeft': 0.5,
                'mouthPressRight': 0.5,
            },
            hand_points=tuple((0.48, 0.50) for _ in range(5)),
        )
        self.assertGreater(puzzled.primary_features.confusion_expression, calm.primary_features.confusion_expression + 0.3)
        self.assertTrue(puzzled.hand_near_face)

        # Holding a phone near the lower face must NOT count as chin-resting confusion.
        holding_phone = make_obs(
            1.0,
            hand_points=tuple((0.48, 0.54) for _ in range(5)),
            phone=True,
        )
        self.assertTrue(holding_phone.phone_near_hand)
        self.assertFalse(holding_phone.hand_near_face)

    def test_side_camera_protection_yaw_oscillation_and_drowsiness_excludes_reading(self):
        # Uncalibrated side camera at yaw=43 deg must NOT accumulate head_turn_seconds.
        uncal_settings = VisionSettings(neutral_yaw=None, neutral_pitch=8.0)
        tracker = VisualCueTracker(uncal_settings)
        for i in range(50):
            snap = tracker.update(make_obs(i * 0.25, yaw=43.0, pitch=8.0))
        self.assertEqual(snap.head_turn_seconds, 0.0)

        # Calibrated side camera detects genuine turn away from study area.
        cal_settings = VisionSettings(neutral_yaw=43.0, neutral_pitch=8.0)
        tracker = VisualCueTracker(cal_settings)
        for i in range(50):
            snap = tracker.update(make_obs(i * 0.25, yaw=72.0, pitch=8.0))
        self.assertGreaterEqual(snap.head_turn_seconds, 11.0)

        # Rapid left-right looking around works even without calibration.
        tracker.reset()
        yaws = [10.0, 38.0, 8.0, 40.0, 10.0, 39.0]
        for idx, y in enumerate(yaws):
            snap = tracker.update(make_obs(idx * 0.5, yaw=y, pitch=8.0))
        self.assertGreaterEqual(snap.yaw_switches_30s, 4)

        # Downward paper reading must NOT trigger false PERCLOS drowsiness.
        tracker = VisualCueTracker(cal_settings)
        for i in range(45):
            snap = tracker.update(
                make_obs(
                    i * 0.25,
                    yaw=43.0,
                    pitch=30.0,  # head_down
                    blendshapes={'eyeBlinkLeft': 0.75, 'eyeBlinkRight': 0.75, 'eyeLookDownLeft': 0.7, 'eyeLookDownRight': 0.7},
                )
            )
        self.assertEqual(snap.eyes_closed_seconds, 0.0)
        self.assertEqual(snap.perclos_30s, 0.0)

        # Upright eye closure + yawning properly registers drowsiness cues.
        tracker.reset()
        for i in range(45):
            snap = tracker.update(
                make_obs(
                    i * 0.25,
                    yaw=43.0,
                    pitch=8.0,
                    blendshapes={'eyeBlinkLeft': 0.75, 'eyeBlinkRight': 0.75, 'jawOpen': 0.62 if i < 10 else 0.05},
                )
            )
        self.assertGreater(snap.perclos_30s, 0.5)
        self.assertGreaterEqual(snap.eyes_closed_seconds, 10.0)
        self.assertEqual(snap.yawn_count_120s, 1)


class MultimodalFusionTests(unittest.TestCase):
    def test_confusion_requires_corroboration_and_waits_for_typing_pause(self):
        estimator = MultimodalStateEstimator(VisionSettings(cooldown_seconds=60))

        # Single cue (expression alone) stays at Level 1 subtle ambient cue, never popping up.
        for sec in range(6):
            vis = VisualCueSnapshot(timestamp=float(sec), valid_face=True, expression_score=0.55, expression_seconds=4.5)
            est = estimator.evaluate(float(sec), focus_active=True, visual=vis)
        self.assertEqual(est.confused_level, 1)
        self.assertEqual(est.ambient_cue, 'thinking_cue')
        self.assertIsNone(est.feedback_event)

        # Corroborated cues (expression + chin-rest) while user is typing: deferred by timing check!
        for sec in range(6, 10):
            vis = VisualCueSnapshot(
                timestamp=float(sec), valid_face=True, expression_score=0.6, expression_seconds=5.0, hand_face_seconds=5.5
            )
            typing_act = ActivitySummary(
                timestamp=float(sec), category='study', idle_seconds=0.4, actively_typing=True, input_paused=False
            )
            est = estimator.evaluate(float(sec), focus_active=True, visual=vis, activity=typing_act)
            self.assertIsNone(est.feedback_event)

        # Once user stops typing and remains stuck (chin-rest + expression + stagnation), Level 2 fires after hold.
        fired = None
        for sec in range(10, 15):
            vis = VisualCueSnapshot(
                timestamp=float(sec), valid_face=True, expression_score=0.6, expression_seconds=6.0, hand_face_seconds=6.5
            )
            paused_act = ActivitySummary(
                timestamp=float(sec),
                category='study',
                idle_seconds=12.0,
                study_stagnation_seconds=48.0,
                actively_typing=False,
                input_paused=True,
            )
            est = estimator.evaluate(float(sec), focus_active=True, learning_mode='computer', visual=vis, activity=paused_act)
            if est.feedback_event is not None:
                fired = est.feedback_event
        self.assertIsNotNone(fired)
        self.assertEqual(fired.kind, 'confused')
        self.assertIsNotNone(fired.behavior_id)

    def test_distraction_respects_dual_monitor_coding_and_paper_mode(self):
        estimator = MultimodalStateEstimator(VisionSettings(cooldown_seconds=60))

        # Dual-monitor coding: head turned in computer mode, but actively typing -> NOT distracted.
        for sec in range(6):
            vis = VisualCueSnapshot(timestamp=float(sec), valid_face=True, head_turn_seconds=14.0)
            coding = ActivitySummary(
                timestamp=float(sec), category='study', idle_seconds=0.3, actively_typing=True, input_paused=False
            )
            est = estimator.evaluate(float(sec), focus_active=True, learning_mode='computer', visual=vis, activity=coding)
            self.assertEqual(est.distracted_level, 0)
            self.assertIsNone(est.feedback_event)

        # Paper mode: turned head without typing -> NOT distracted (reading paper on desk).
        for sec in range(6, 12):
            vis = VisualCueSnapshot(timestamp=float(sec), valid_face=True, head_turn_seconds=15.0)
            est = estimator.evaluate(float(sec), focus_active=True, learning_mode='paper', visual=vis)
            self.assertEqual(est.distracted_level, 0)

        # Sustained entertainment window dwell -> Level 2 distracted reminder.
        fired = None
        for sec in range(12, 17):
            ent = ActivitySummary(
                timestamp=float(sec), category='entertainment', idle_seconds=5.0, entertainment_seconds=28.0, input_paused=True
            )
            est = estimator.evaluate(float(sec), focus_active=True, learning_mode='computer', activity=ent)
            if est.feedback_event is not None:
                fired = est.feedback_event
        self.assertIsNotNone(fired)
        self.assertEqual(fired.kind, 'distracted')
        self.assertIn('查资料', fired.text)


class CompanionMultimodalIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='momo-confusion-distract-')
        self.now = 1000.0
        self.wall = datetime(2026, 12, 2, 15, 0, tzinfo=LOCAL_ZONE)
        self.c = Companion(Store(Path(self.temp.name)), tray_enabled=False, music_autostart=False)
        self.c.timer.stop()
        self.c.session.clock = lambda: self.now
        self.c.session.wall_clock = lambda: self.wall
        self.c.history.clock = lambda: self.wall
        self.c.memory.clock = lambda: self.wall
        self.c.reminder_gate.clock = lambda: self.now
        self.c.coach.configure(global_cooldown_seconds=0, kind_cooldown_seconds=0)
        self.c.state_estimator.settings.cooldown_seconds = 30
        self.c.panel.duration.setValue(25)
        self.c.panel.task.setText('推导宽平稳随机过程自相关性质')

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

    def advance(self, seconds: int = 1):
        for _ in range(seconds):
            self.now += 1.0
            self.wall += timedelta(seconds=1)
            self.c.on_tick()

    def test_end_to_end_confusion_and_distraction_lifecycle_and_button_scales(self):
        c = self.c
        self.assertTrue(c.memory.set_enabled(True))
        sample_state = {'cat': 'study', 'tok': 'pdf_doc', 'idle': 20.0}
        c.activity_sampler = lambda ts: ActivitySample(ts, sample_state['cat'], sample_state['tok'], sample_state['idle'])
        c.set_activity_sensing(True)
        c.begin()
        round_id = c.session.round_id

        # 1) Trigger Level 1 subtle thinking cue first, then Level 2 corroborated confusion.
        for step in range(30):
            sample_state['idle'] = 15.0 + step
            self.advance(1)
        self.assertEqual(c.ambient_cue, 'thinking_cue')
        self.assertIn('可拆解', c.pet.badge.text())

        # Add visual chin-rest + expression cue -> confirms Level 2 confusion.
        for _ in range(4):
            self.now += 1.0
            self.wall += timedelta(seconds=1)
            c.receive_visual_cues(
                VisualCueSnapshot(
                    timestamp=self.now, valid_face=True, expression_score=0.58, expression_seconds=5.0, hand_face_seconds=6.0
                )
            )
            c.on_tick()

        reminders = c.history.reminders(session_id=round_id)
        self.assertEqual(len(reminders), 1)
        conf_rem = reminders[0]
        self.assertEqual((conf_rem['kind'], conf_rem['source']), ('confused', 'multimodal'))

        # Verify bubble buttons fit cleanly at all supported pet scales (70%, 100%, 160%).
        for scale in (70, 100, 160):
            c.pet.set_scale(scale)
            bubble = c.pet.bubble
            self.assertFalse(bubble.label.geometry().intersects(bubble.actions.geometry()))
            for key, btn in bubble.action_buttons.items():
                if btn.isVisible():
                    self.assertGreaterEqual(btn.height(), 24)
                    self.assertLessEqual(btn.fontMetrics().horizontalAdvance(btn.text()), btn.width() - 4)

        # Respond 'thinking' -> pauses both confused and care reminders and links behavior feedback.
        self.assertTrue(c.respond_to_reminder(conf_rem['id'], 'thinking'))
        self.assertTrue(c.reminder_gate.confused_paused)
        self.assertTrue(c.reminder_gate.care_paused)

        # 2) Clear visual cues and switch foreground to entertainment for 28s -> triggers distracted.
        c._latest_visual_cues = None
        sample_state['cat'] = 'entertainment'
        sample_state['tok'] = 'ent_video'
        sample_state['idle'] = 6.0
        self.advance(35)

        reminders = c.history.reminders(session_id=round_id)
        dist_rems = [r for r in reminders if r['kind'] == 'distracted']
        self.assertEqual(len(dist_rems), 1)
        dist_rem = dist_rems[0]

        for scale in (70, 100, 160):
            c.pet.set_scale(scale)
            bubble = c.pet.bubble
            for key, btn in bubble.action_buttons.items():
                if btn.isVisible():
                    self.assertLessEqual(btn.fontMetrics().horizontalAdvance(btn.text()), btn.width() - 4)

        # Respond 'research' -> marks behavior as research and pauses distracted for 5 min.
        self.assertTrue(c.respond_to_reminder(dist_rem['id'], 'research'))
        self.assertTrue(c.reminder_gate.distracted_paused)

        c.stop()
        summary = c.history.learning_summary('session', round_id)
        self.assertIsNotNone(summary)
        self.assertIn('疑似卡壳困惑', summary['local_text'])
        self.assertIn('疑似注意力分散', summary['local_text'])
        self.assertIn('标记为查资料', summary['local_text'])

        # Check HistoryPanel & CompanionSettings UI rendering of new records.
        c.show_history()
        c.history_panel.refresh_data()
        self.assertGreaterEqual(c.history_panel.behavior_table.rowCount(), 2)
        c.show_companion_settings()
        self.assertTrue(c.companion_settings.activity.isChecked())
        self.assertIn('困惑关怀', c.companion_settings.records.toPlainText())
        self.assertIn('分心提醒', c.companion_settings.records.toPlainText())

    def test_support_memory_reduces_repeated_declined_confused_and_drowsy_rest_flow(self):
        c = self.c
        self.assertTrue(c.memory.set_enabled(True))
        c.state_estimator.settings.cooldown_seconds = 30

        # Across 3 study rounds, user repeatedly says 'thinking' to confused reminders -> memory reduces future interruptions.
        for idx in range(3):
            c.begin()
            for step in range(4):
                self.now += 1.0
                self.wall += timedelta(seconds=1)
                c.receive_visual_cues(
                    VisualCueSnapshot(
                        timestamp=self.now, valid_face=True, expression_score=0.6, expression_seconds=5.0, hand_face_seconds=6.0
                    )
                )
            rems = [r for r in c.history.reminders(session_id=c.session.round_id) if r['kind'] == 'confused']
            self.assertEqual(len(rems), 1)
            self.assertTrue(c.respond_to_reminder(rems[0]['id'], 'thinking'))
            c.stop()

        self.assertTrue(c.memory.preferences(c.learning_mode())['confused'].reduce_interruptions)

        # In round 4, automatic confused popup is suppressed by learned preference, while drowsy distraction still works.
        c.begin()
        fourth_round = c.session.round_id
        for _ in range(4):
            self.now += 1.0
            self.wall += timedelta(seconds=1)
            c.receive_visual_cues(
                VisualCueSnapshot(
                    timestamp=self.now, valid_face=True, expression_score=0.6, expression_seconds=5.0, hand_face_seconds=6.0
                )
            )
        self.assertEqual([r for r in c.history.reminders(session_id=fourth_round) if r['kind'] == 'confused'], [])

        # Drowsiness triggers distracted with 'rest_now' option; clicking it starts break and preserves focus round.
        for _ in range(4):
            self.now += 1.0
            self.wall += timedelta(seconds=1)
            c.receive_visual_cues(
                VisualCueSnapshot(
                    timestamp=self.now, valid_face=True, eyes_closed_seconds=3.0, perclos_30s=0.45, yawn_count_120s=1
                )
            )
        dist_rems = [r for r in c.history.reminders(session_id=fourth_round) if r['kind'] == 'distracted']
        self.assertEqual(len(dist_rems), 1)
        self.assertIn('犯困', dist_rems[0]['text'])
        self.assertTrue(c.respond_to_reminder(dist_rems[0]['id'], 'rest_now'))
        self.assertEqual(c.session.kind, 'break')
        self.assertEqual(c._suspended_focus.round_id, fourth_round)


if __name__ == '__main__':
    unittest.main()

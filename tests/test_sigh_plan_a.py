"""Synthetic checks for the local, training-free sigh pipeline."""
from pathlib import Path
from threading import Event
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from study_pet.audio_sensing import (HOP_SECONDS,WINDOW_SECONDS,SighCandidate,SighGate,
    AudioSensing,acoustic_sigh_profile)
from study_pet.playback_meter import system_playback_peak
from study_pet.perception import Box,FaceFeatures,Observation,VisionSettings
from study_pet.storage import Store
from study_pet.ui import Companion,STYLE
from study_pet.vision_behavior import VisualCueTracker

APP=QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False);APP.setStyleSheet(STYLE)


class SighAudioPlanTests(unittest.TestCase):
    def test_acoustic_profile_separates_airflow_impulse_and_silence(self):
        rate=16000;n=round(rate*WINDOW_SECONDS);rng=np.random.default_rng(9)
        envelope=np.sin(np.linspace(0,np.pi,n))**2
        breath=(rng.normal(0,.03,n)*envelope).astype(np.float32)
        impulse=np.zeros(n,dtype=np.float32);impulse[n//2]=.8
        self.assertTrue(acoustic_sigh_profile(breath,rate).breath_like)
        self.assertFalse(acoustic_sigh_profile(impulse,rate).breath_like)
        self.assertFalse(acoustic_sigh_profile(np.zeros(n,dtype=np.float32),rate).breath_like)

    def test_quarter_second_windows_breathing_mix_and_playback(self):
        self.assertEqual(HOP_SECONDS,.25)
        gate=SighGate();scores={'Sigh':.38,'Breathing':.34}
        cue=SimpleNamespace(breath_like=True)
        self.assertIsNone(gate.observe(scores,.975,acoustic=cue,sensitivity='sensitive'))
        self.assertIsNotNone(gate.observe(scores,1.225,acoustic=cue,sensitivity='sensitive'))
        gate=SighGate()
        self.assertIsNone(gate.observe({'Sigh':.6},.975,playback_active=True))
        self.assertIsNone(gate.observe({'Sigh':.6},1.225,playback_active=True))
        self.assertIsNone(gate.observe({'Sigh':.8,'Music':.7},1.5,playback_active=True))
        self.assertIsNone(gate.observe({'Sigh':.85},2.0,playback_active=True))
        self.assertIsNotNone(gate.observe({'Sigh':.85},2.25,playback_active=True))

    def test_playback_probe_and_status_are_safe(self):
        value=system_playback_peak()
        self.assertTrue(value is None or 0<=value<=1)
        sensing=AudioSensing(listener=lambda stop,report:None)
        try:
            sensing._stop=Event()
            sensing._wanted=True;sensing._serial=1
            sensing._handle_message(1,'listening',None)
            self.assertIn('均衡',sensing.status)
            sensing._handle_message(1,'playback',True)
            self.assertIn('电脑外放',sensing.status)
        finally:sensing.shutdown()


class SighVisualPlanTests(unittest.TestCase):
    def setUp(self):self.tracker=VisualCueTracker(VisionSettings())

    def sample(self,t,jaw=0.,funnel=0.,shoulder=None):
        box=Box(.2,.1,.5,.5)
        face=FaceFeatures(box,(('jawOpen',jaw),('mouthFunnel',funnel)),yaw=0.,pitch=0.)
        body=tuple((.5,shoulder if i in (5,6) else .5,.9) for i in range(17)) if shoulder is not None else ()
        return Observation(t,faces=(box,),face_features=(face,),primary_face=0,primary_id=1,
                           face_state='single',body_points=body)

    def test_speech_oscillation_vetoes(self):
        for index,jaw in enumerate((.03,.30,.04,.32,.03,.31)):
            self.tracker.update(self.sample(index*.2,jaw))
        self.assertEqual(self.tracker.sigh_visual_check(1.0),'speaking')

    def test_mouth_or_shoulder_corrob_and_missing_neutral(self):
        self.assertEqual(self.tracker.sigh_visual_check(1.),'neutral')
        self.tracker.update(self.sample(1.,funnel=.2))
        self.assertEqual(self.tracker.sigh_visual_check(1.),'corroborated')
        self.tracker.reset()
        for index,shoulder in enumerate((.50,.49,.505)):
            self.tracker.update(self.sample(index*.2,shoulder=shoulder))
        self.assertEqual(self.tracker.sigh_visual_check(.4),'corroborated')


class SighCompanionPlanTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.c=Companion(Store(Path(self.temp.name)),tray_enabled=False,music_autostart=False)
        self.c.timer.stop();self.now=time.monotonic();self.c.session.clock=lambda:self.now
        self.c.audio_enabled=True;self.c.coach.configure(global_cooldown_seconds=0,kind_cooldown_seconds=0)
        self.c.begin();self.c.set_care_mode('balanced')

    def tearDown(self):
        c=self.c;c.timer.stop();c.camera_panel=None;c.vision_controller=None
        APP.aboutToQuit.disconnect(c.shutdown_audio);APP.aboutToQuit.disconnect(c.summary_service.shutdown)
        c.shutdown_vision();c.shutdown_chat();c.shutdown_audio();c.shutdown_music();c.summary_service.shutdown()
        for timer in (c.pet.canvas._animation,c.pet.canvas._click_timer,c.pet._bubble_timer,
                      c.pet._mood_timer,c.pet._screen_timer):timer.stop()
        for widget in (c.companion_settings,c.panel,c.pet):
            if widget is not None:widget.hide();widget.deleteLater()
        APP.sendPostedEvents(None,QEvent.Type.DeferredDelete);APP.processEvents();self.temp.cleanup()

    def camera(self,result='corroborated',presence='present'):
        self.c.vision_controller=SimpleNamespace(state='running')
        self.c.camera_panel=SimpleNamespace(_video_mode=False,
            settings=VisionSettings(),
            visual_cues=SimpleNamespace(sigh_visual_check=Mock(return_value=result)))
        self.c._presence=presence

    def test_present_visual_confirmation_triggers_once(self):
        self.camera();self.c.receive_sigh(SighCandidate(self.now,.8))
        self.assertEqual(len(self.c.history.reminders()),1)

    def test_speaking_away_and_unknown_are_rejected(self):
        self.camera('speaking');self.c.receive_sigh(SighCandidate(self.now,.8))
        self.assertEqual(self.c.history.reminders(),[])
        self.c.camera_panel.visual_cues.sigh_visual_check.return_value='corroborated'
        for presence in ('away','unknown'):
            self.c._presence=presence;self.c.receive_sigh(SighCandidate(self.now,.8))
        self.assertEqual(self.c.history.reminders(),[])

    def test_idle_detection_after_focus_only_disabled(self):
        self.c.stop();self.c.audio_focus_only=False;self.camera()
        self.c.receive_sigh(SighCandidate(self.now,.8))
        self.assertEqual(len(self.c.history.reminders()),1)
        self.assertIsNone(self.c.history.reminders()[0]['session_id'])

    def test_unobserved_audio_rejects_playback(self):
        self.c.receive_sigh(SighCandidate(self.now,.8,playback_active=True))
        self.assertEqual(self.c.history.reminders(),[])

    def test_settings_persist_focus_only_and_sensitivity(self):
        self.c.audio_enabled=False
        self.c.set_audio_focus_only(False);self.c.set_sigh_sensitivity('sensitive')
        self.assertFalse(self.c.store.get('audio_focus_only'))
        self.assertEqual(self.c.store.get('sigh_sensitivity'),'sensitive')
        self.c.show_companion_settings()
        self.assertFalse(self.c.companion_settings.audio_focus_only.isChecked())
        self.assertEqual(self.c.companion_settings.sigh_sensitivity.currentData(),'sensitive')

import unittest
from dataclasses import replace
import time
import tempfile
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QObject,Signal,Qt,QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QComboBox

from study_pet.camera_ui import CameraPanel
from study_pet.perception import Box,FaceFeatures,Observation,PhoneAttention,VisionSettings
from study_pet.face_tracking import PrimaryFaceTracker
from study_pet.ui import Companion,STYLE
from study_pet.storage import Store

APP=QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False)
APP.setStyleSheet(STYLE)


class FakeController(QObject):
    state_changed=Signal(str,str);devices_changed=Signal(object);frame_ready=Signal(object)
    observation_ready=Signal(object)
    def __init__(self):
        super().__init__();self.state='off';self.starts=[];self.start_options=[];self.stops=0;self.scans=0
    @property
    def active(self):return self.state in {'starting','running','stopping'}
    def refresh_devices(self):self.scans+=1
    def start(self,*args,**options):
        self.starts.append(args);self.start_options.append(options)
        self.state='running';self.state_changed.emit('running','已开启');return True
    def stop(self):self.stops+=1;self.state='off';self.state_changed.emit('off','已关闭')


class CameraUiTests(unittest.TestCase):
    def setUp(self):
        self.controller=FakeController();self.focus=True;self.visible=True
        self.panel=CameraPanel(self.controller,VisionSettings(phone_seconds=3),context=lambda:(self.focus,self.visible))
        self.events=[];self.saved=[]
        self.panel.feedback_requested.connect(self.events.append);self.panel.settings_changed.connect(self.saved.append)
        self.panel.show();APP.processEvents()

    def tearDown(self):
        self.panel.close();self.panel.deleteLater()
        APP.sendPostedEvents(None,QEvent.Type.DeferredDelete);APP.processEvents()

    def frames(self,brow=0.,phone=True):
        for i in range(17):
            points=tuple((.48,.6) for _ in range(8))
            face,device=Box(.2,.1,.5,.3),Box(.4,.4,.6,.8,.9)
            o=Observation(i*.25,(device,) if phone else (),(points,), (face,),brow,
                face_features=(FaceFeatures(face),) if phone else (),
                phone_attention=PhoneAttention(i*.25,None,True,'looking',device) if phone else None)
            self.controller.observation_ready.emit(o)
            self.controller.frame_ready.emit({'width':16,'height':12,'rgb':bytes(16*12*3)})

    def test_default_is_off_and_device_selection_starts_explicitly(self):
        self.assertEqual(self.controller.starts,[])
        self.panel.on_devices([{'name':'测试摄像头','index':2,'backend':700}])
        QTest.mouseClick(self.panel.start,Qt.MouseButton.LeftButton)
        self.assertEqual(self.controller.starts,[(2,700)])
        self.panel.close();self.assertEqual(self.controller.stops,1)
        self.assertIsNone(self.panel.preview.image)

    def test_running_observations_link_to_feedback_once(self):
        self.controller.start(0,700);self.frames()
        self.assertEqual([event.kind for event in self.events],['phone'])
        self.assertIsNotNone(self.panel.preview.image)
        self.assertIn('刚刚提醒',self.panel.notice.text())

    def test_already_delivered_episode_does_not_restart_shared_cooldown(self):
        self.controller.start(0,700)
        self.panel.settings.cooldown_seconds=30
        self.calibrated_frames(0.,39.,phone=True)
        self.assertEqual([e.kind for e in self.events],['phone'])
        self.assertEqual(self.panel.policy.cooldown_remaining(39.),0.)
        self.calibrated_frames(39.25,6.,score=.95,phone=True)
        self.assertEqual([e.kind for e in self.events],['phone','care'])

    def test_one_pipeline_is_shown_without_a_picker_and_keeps_camera_fallbacks(self):
        names = [label.text() for label in self.panel.findChildren(QLabel)]
        self.assertTrue(any('YOLO26s + RTMPose-s' in name for name in names))
        self.assertFalse(any('YOLO' in box.itemText(i)
                             for box in self.panel.findChildren(QComboBox) for i in range(box.count())))
        self.panel.on_devices([{'name':'测试摄像头','index':2,'backend':700,
                                'alternatives':[(5,1400)]}])
        self.assertEqual(self.controller.starts, [])
        self.panel.toggle_capture()
        self.assertEqual(self.controller.start_options[-1], {'alternatives': [(5,1400)]})
        self.panel.toggle_capture()
        with patch('study_pet.camera_ui.QFileDialog.getOpenFileName',return_value=('clip.avi','')):
            self.panel.open_video()
        self.assertEqual(self.controller.starts[-1], ('clip.avi',))
        self.assertEqual(self.controller.start_options[-1], {})

    def test_video_test_and_hidden_pet_do_not_trigger(self):
        self.controller.start('video.avi');self.panel._video_mode=True;self.frames()
        self.assertEqual(self.events,[])
        self.panel._video_mode=False;self.visible=False;self.frames()
        self.assertEqual(self.events,[])

    def test_video_never_publishes_presence_cues_or_history(self):
        published=[]
        for signal in (self.panel.presence_changed, self.panel.behavior_ready, self.panel.visual_cues_ready):
            signal.connect(published.append)
        self.panel._video_mode=True
        self.controller.start('video.avi')
        self.frames()
        self.controller.stop()
        self.assertEqual(published,[])
        self.assertEqual(self.events,[])

    def test_real_time_desk_status_relock_and_compact_layout(self):
        self.controller.start(0,700)
        self.panel.resize(860,620)
        self.panel.settings.neutral_yaw=12.
        self.panel.settings.neutral_pitch=None
        self.panel.update_baseline_label()
        face, phone = Box(.25,.1,.65,.4), Box(.46,.65,.58,.8)
        o = Observation(1., phones=(phone,), faces=(face,), primary_id=5,
                        face_features=(FaceFeatures(face, yaw=10., pitch=15.),),
                        phone_attention=PhoneAttention(1., 5, True, 'looking', phone, (.51, .76)))
        self.panel.on_observation(o)
        self.panel.update_diagnostics(force=True)
        self.assertIn('正在看手机', self.panel.phone_state.text())
        self.panel.side_tabs.setCurrentIndex(1)
        APP.processEvents()
        self.assertTrue(self.panel.diagnostics.isVisible())
        self.assertLess(self.panel.preview.geometry().bottom(), self.panel.status.geometry().top())
        self.controller.relock=lambda:True
        self.panel.relock_primary_user()
        self.panel.on_observation(o)
        self.assertIsNone(self.panel._observation)
        self.assertEqual(self.panel.phone_state.styleSheet(),'')
        self.panel.on_observation(replace(o, primary_id=6, phone_attention=PhoneAttention(1., 6, False, 'ear')))
        self.panel.update_diagnostics(force=True)
        self.assertIn('耳侧', self.panel.phone_state.text())
        self.assertEqual(self.panel.policy.phone_duration,0.)

    def test_pause_settings_and_error_clear_pending_evidence(self):
        self.controller.start(0,700)
        QTest.mouseClick(self.panel.snooze,Qt.MouseButton.LeftButton);self.frames()
        self.assertEqual(self.events,[])
        self.panel.phone.setChecked(False)
        self.assertFalse(self.saved[-1]['phone_enabled'])
        self.controller.state='error';self.controller.state_changed.emit('error','设备已断开')
        self.assertIsNone(self.panel.preview.image)
        self.assertEqual(self.panel.policy.phone_duration,0.)
        self.assertIn('设备已断开',self.panel.status.text())

    def test_calibration_stores_only_numeric_baseline(self):
        self.controller.start(0,700);self.panel.begin_calibration();self.frames(brow=.2,phone=False)
        self.assertIsNone(self.panel.calibration)
        self.assertAlmostEqual(self.saved[-1]['baseline'],.2)
        self.assertEqual(self.events,[])
        self.assertAlmostEqual(self.panel.brow.value(),.45)
        self.assertIn('0.45',self.panel.baseline_label.text())
        QTest.mouseClick(self.panel.apply_recommended,Qt.MouseButton.LeftButton)
        self.assertAlmostEqual(self.panel.brow.value(),.38)

    def test_fast_preview_does_not_accumulate_duplicate_detection_evidence(self):
        self.controller.start(0,700)
        self.frames(phone=False)
        for _ in range(120):
            self.controller.frame_ready.emit({'width':16,'height':12,'rgb':bytes(16*12*3)})
        self.assertEqual(self.events,[])
        self.assertEqual(self.panel.policy.phone_duration,0.)

    def test_manual_point_one_threshold_survives_calibration_and_restore(self):
        self.controller.start(0,700);self.panel.brow.setValue(.10)
        self.panel.begin_calibration();self.frames(brow=.2,phone=False)
        settings=VisionSettings.from_dict(self.saved[-1])
        self.assertEqual(settings.brow_threshold,.10)
        self.assertEqual(self.panel.settings.brow_threshold,.10)
        self.assertIn('实际生效阈值：0.10',self.panel.baseline_label.text())

    def test_diagnostics_distinguish_detection_from_gaze(self):
        self.controller.start(0,700)
        self.controller.observation_ready.emit(Observation(0.,(Box(.4,.4,.6,.8,.9),),faces=(Box(.2,.1,.4,.3),)))
        self.assertIn('已识别手机，等待视线判断',self.panel.diagnostics.text())
        self.assertIn('90%',self.panel.details.text())
        self.panel.focus_only.setChecked(True);self.focus=False;self.panel.update_diagnostics(force=True)
        self.assertIn('尚未开始专注计时',self.panel.diagnostics.text())

    def test_resolved_fake_face_does_not_display_multiple_people_or_block_calibration(self):
        self.controller.start(0,700);tracker=PrimaryFaceTracker()
        main=Box(.2,.05,.6,.4)
        for i in range(50):
            t=round(i*.1,2);shift=min(.05,max(0.,(i-8)*.005))
            phone=Box(.45+shift,.45,.70+shift,.9,.9)
            fake=Box(.47+shift,.47,.52+shift,.53)
            faces=(main,fake) if i>=8 else (main,)
            features=tuple(FaceFeatures(box,(('browDownLeft',.1 if j==0 else .99),
                ('browDownRight',.1 if j==0 else .99))) for j,box in enumerate(faces))
            o=tracker.update(Observation(t,(phone,),faces=faces,phone_timestamp=t,face_features=features))
            if i==18:self.panel.begin_calibration()
            self.controller.observation_ready.emit(o)
        self.panel.update_diagnostics(force=True)
        self.assertEqual(o.filtered_faces,(1,));self.assertIn('已排除疑似手机假脸',self.panel.details.text())
        self.assertNotIn('多人',self.panel.diagnostics.text())
        self.assertIsNone(self.panel.calibration);self.assertAlmostEqual(self.panel.settings.baseline,.1)

    def test_face_diagnostics_are_logged_by_parent_without_recording_features(self):
        self.controller.start(0,700)
        o=Observation(time.monotonic(),faces=(Box(.2,.1,.5,.4),Box(.43,.43,.47,.47)),
            face_state='uncertain',face_reason='phone_candidate_pending',primary_face=0,primary_id=1)
        with self.assertLogs('study_pet.face_tracking',level='INFO') as captured:
            self.controller.observation_ready.emit(o)
        self.assertIn('reason=phone_candidate_pending',captured.output[0])
        self.assertIn('candidates=2',captured.output[0])
        self.assertNotIn('blendshape',captured.output[0])

    def test_small_panel_keeps_values_readable_and_plus_minus_work(self):
        self.panel.resize(860,620);APP.processEvents()
        for control,step in ((self.panel.phone_duration,1),(self.panel.care_duration,1),
                             (self.panel.cooldown,1),(self.panel.brow,.01)):
            self.panel.settings_scroll.ensureWidgetVisible(control);APP.processEvents()
            editor=control.lineEdit()
            self.assertGreaterEqual(editor.height(),editor.fontMetrics().height()+4)
            self.assertGreaterEqual(editor.width(),editor.fontMetrics().horizontalAdvance(control.text())+8)
            self.assertEqual(control.plus_button.text(),'+');self.assertEqual(control.minus_button.text(),'−')
            original=control.value()
            QTest.mouseClick(control.plus_button,Qt.MouseButton.LeftButton)
            self.assertAlmostEqual(control.value(),original+step)
            QTest.mouseClick(control.minus_button,Qt.MouseButton.LeftButton)
            self.assertAlmostEqual(control.value(),original)
            control.setValue(control.maximum());self.assertFalse(control.plus_button.isEnabled())
            control.setValue(control.minimum());self.assertFalse(control.minus_button.isEnabled())
        self.assertTrue(self.panel.settings_scroll.verticalScrollBar().isVisible())

    def calibrated_frames(self,start,seconds,score=.1,pitch=8.,phone=False):
        for index in range(round(seconds*4)+1):
            face=Box(.2,.1,.5,.4)
            feature=FaceFeatures(face,(('browDownLeft',score),('browDownRight',score)),
                yaw=43.,pitch=pitch,brow_geometry=.3)
            o=Observation(start+index*.25,phones=(Box(.4,.4,.6,.8,.9),) if phone else (),
                hands=(tuple((.48,.6) for _ in range(8)),) if phone else (),faces=(face,),
                brow_score=score,face_features=(feature,),primary_face=0,primary_id=1,face_state='single',
                phone_attention=PhoneAttention(start+index*.25,1,True,'looking',Box(.4,.4,.6,.8,.9)) if phone else None)
            self.controller.observation_ready.emit(o)

    def test_two_step_side_view_calibration_applies_personal_action_threshold(self):
        self.controller.start(0,700);self.panel.begin_calibration()
        self.calibrated_frames(0.,3.5,score=.1)
        self.assertEqual(self.panel.settings.neutral_yaw,43.)
        self.assertEqual(self.panel.settings.neutral_pitch,8.)
        self.panel.begin_frown_calibration();self.calibrated_frames(4.,3.5,score=.7)
        self.assertIsNone(self.panel.calibration)
        self.assertAlmostEqual(self.panel.settings.frown_baseline,.7)
        self.assertAlmostEqual(self.panel.settings.brow_threshold,.4)
        self.assertIn('已应用',self.panel.notice.text())

    def test_recording_disabled_keeps_head_care_but_does_not_emit_storage_records(self):
        self.controller.start(0,700)
        self.panel.settings.neutral_yaw=43.;self.panel.settings.neutral_pitch=8.
        self.panel.settings.head_seconds=10;self.panel.learning_mode.setCurrentIndex(0)
        self.panel.record.setChecked(False)
        records=[];self.panel.behavior_ready.connect(records.append)
        self.calibrated_frames(0.,12.,pitch=33.)
        self.assertEqual([event.kind for event in self.events],['head_down'])
        self.assertIsNone(self.events[0].behavior_id)
        self.assertEqual(records,[])

    def test_reenabling_records_does_not_backfill_disabled_time(self):
        self.controller.start(0,700);self.panel.record.setChecked(False)
        self.calibrated_frames(0.,8.,phone=True)
        records=[];self.panel.behavior_ready.connect(records.append)
        self.panel.record.setChecked(True);self.calibrated_frames(8.25,4.,phone=True)
        phones=[event for event in records if event['type']=='phone']
        self.assertTrue(phones)
        self.assertLessEqual(max(event['duration'] for event in phones),4.)


class CompanionVisionTests(unittest.TestCase):
    def test_stable_observations_reach_pet_and_hidden_pet_stays_hidden(self):
        temporary=tempfile.TemporaryDirectory(prefix='pet-camera-link-')
        companion=Companion(Store(Path(temporary.name)),tray_enabled=False)
        try:
            with patch('study_pet.camera.VisionController.refresh_devices'):
                companion.show_camera()
            panel=companion.camera_panel;controller=companion.vision_controller
            self.assertEqual(controller.state,'off')
            self.assertIsNone(controller.process)
            companion.session.start(1,'测试任务')
            panel.phone_duration.setValue(3);controller.set_state('running','测试观察')
            def feed(start):
                for i in range(17):
                    face,phone=Box(.2,.1,.5,.3),Box(.4,.4,.6,.8,.9)
                    o=Observation(start+i*.25,(phone,),
                        (tuple((.48,.6) for _ in range(8)),),(face,),face_features=(FaceFeatures(face),),
                        phone_attention=PhoneAttention(start+i*.25,None,True,'looking',phone))
                    panel.on_observation(o)
                    panel.on_frame({'width':16,'height':12,'rgb':bytes(16*12*3)})
            feed(0.)
            self.assertEqual(companion.pet.canvas.mood,'remind')
            self.assertIn('手机',companion.pet.bubble.raw_text)
            self.assertEqual(companion.store.get('vision')['phone_seconds'],3)
            companion.pet.hide();feed(200.)
            self.assertFalse(companion.pet.isVisible())
            self.assertEqual(panel.policy.phone_duration,0.)
        finally:
            companion.shutdown_vision();companion.camera_panel.close()
            companion.timer.stop();companion.pet.hide();companion.panel.hide()
            companion.camera_panel.deleteLater();companion.pet.deleteLater();companion.panel.deleteLater()
            APP.sendPostedEvents(None,QEvent.Type.DeferredDelete);APP.processEvents();temporary.cleanup()


if __name__=='__main__':unittest.main()

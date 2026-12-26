from dataclasses import replace
import threading
from unittest import TestCase
from unittest.mock import Mock
import numpy as np
from study_pet.care_strategy import HydrationTimer
from study_pet.perception import Box, Observation
from study_pet.vision import PhoneDetector
from study_pet.vision_pipeline import ParallelAnalysis
from study_pet.chat_core import redact_context


class RolesAndROITests(TestCase):
    def test_hydration_excludes_pause_sleep_and_disabled_period(self):
        timer = HydrationTimer()
        for t in range(0, 2696, 5):
            self.assertFalse(timer.update(t,studying=True))
        self.assertFalse(timer.update(3000, studying=False))
        self.assertFalse(timer.update(4000, studying=True))
        self.assertTrue(timer.update(4005,studying=True))
        self.assertFalse(timer.update(4010,studying=True,enabled=False))
        self.assertEqual(timer.elapsed,0)

    def test_hand_slice_and_mapping(self):
        detector = PhoneDetector.__new__(PhoneDetector)
        frame = np.zeros((600,1000,3), np.uint8)
        detector._detect_frame = Mock(return_value=((Box(.25,.25,.75,.75,.9),),()))
        phone, = detector._phones_with_slice(frame,Box(.2,.1,.85,1),(),[(.7,.5)])
        crop = detector._detect_frame.call_args.args[0]
        self.assertEqual(crop.shape[:2],(360,360))
        self.assertAlmostEqual(phone.x1,.61)
        self.assertAlmostEqual(phone.y1,.35)
        self.assertAlmostEqual(phone.x2,.79)
        self.assertAlmostEqual(phone.y2,.65)
        self.assertEqual(detector.hand_roi,Box(.52,.2,.88,.8))

    def test_hand_references_stale_wrong_owner_and_wrist_fallback(self):
        pipeline = ParallelAnalysis(None,None,None,threading.Event(),Mock())
        body = tuple((.4,.6,.9) for _ in range(17))
        o = Observation(1,primary_id=2,primary_person=0,persons=(Box(.1,0,.9,1),),
                        person_fresh=True,person_state='tracked',phone_timestamp=.9,
                        body_points=body,face_state='single',hands=(((.3,.4),(.5,.6)),))
        pipeline.remember_hands(o)
        self.assertEqual(pipeline.hand_points(1.3,2), ((.4,.5),))
        self.assertFalse(pipeline.hand_points(1.7,2))
        self.assertFalse(pipeline.hand_points(1.3,3))
        pipeline.remember_hands(replace(o,hands=()))
        self.assertEqual(pipeline.hand_points(1.2,2),((.4,.6),(.4,.6)))
        pipeline.remember_hands(replace(o,face_state='multiple'))
        self.assertFalse(pipeline.hand_points(1.2,2))

    def test_invalid_or_out_of_scope_points_restore_torso_slice(self):
        detector = PhoneDetector.__new__(PhoneDetector)
        detector._detect_frame = Mock(return_value=((),()))
        frame = np.zeros((400,700,3),np.uint8)
        person = Box(.3,.1,.7,.92)
        detector._phones_with_slice(frame,person,())
        shape = detector._detect_frame.call_args.args[0].shape
        detector._phones_with_slice(frame,person,(),[(.92,.1),(float('nan'),.3)])
        self.assertIsNone(detector.hand_roi)
        self.assertEqual(shape,detector._detect_frame.call_args.args[0].shape)

    def test_redact_optional_cloud_context(self):
        result=redact_context(r'作业 a@school.edu C:\Users\Student\file.exe 13801234567 https://example.org')
        self.assertEqual(result,'作业 '+ ' '.join(['[已隐藏]']*4))

import unittest
from dataclasses import replace

from study_pet.perception import Box, FaceFeatures, Observation, PhoneAttention, VisionSettings, BrowCalibration, ReminderGate
from study_pet.vision_behavior import BehaviorTracker, BrowSignal, head_down


FACE=Box(.3,.12,.6,.5)
PERSON=Box(.15,.06,.8,.98,.95)
PHONE=Box(.4,.5,.6,.85,.9)
HAND=tuple((.48,.6) for _ in range(8))


def observed(t,score=.1,yaw=43.,pitch=8.,quality=True,phone=False):
    feature=FaceFeatures(FACE,(('browDownLeft',score),('browDownRight',score)),
        yaw=yaw,pitch=pitch,quality_ok=quality,brow_geometry=.3)
    return Observation(t,phones=(PHONE,) if phone else (),hands=(HAND,) if phone else (),
        faces=(FACE,),brow_score=score,face_features=(feature,),primary_face=0,primary_id=1,
        face_state='single',persons=(PERSON,),person_fresh=True,
        phone_attention=PhoneAttention(t,1,True,'looking',PHONE) if phone else None)


class PersonalViewTests(unittest.TestCase):
    def test_side_camera_is_calibrated_as_normal_and_relative_pitch_detects_lowering(self):
        settings=VisionSettings(neutral_yaw=43.,neutral_pitch=8.)
        signal=BrowSignal(settings)
        normal=signal.apply(observed(0.))
        self.assertTrue(normal.brow_reliable)
        self.assertFalse(head_down(normal,settings))
        lowered=signal.apply(observed(.2,pitch=31.))
        self.assertTrue(head_down(lowered,settings))

    def test_visible_brow_does_not_average_hidden_far_brow_to_zero(self):
        feature=FaceFeatures(FACE,(('browDownLeft',.8),('browDownRight',.0)),
            yaw=50.,pitch=0.,left_visibility=.06,right_visibility=.015)
        self.assertAlmostEqual(feature.brow_score,.8)

    def test_extreme_turn_quality_loss_and_changed_view_do_not_emit_brow_positives(self):
        signal=BrowSignal(VisionSettings(neutral_yaw=40.))
        for index,kwargs in enumerate(({'yaw':82.},{'quality':False},{'yaw':0.})):
            result=signal.apply(observed(index*.2,score=.95,**kwargs))
            self.assertFalse(result.brow_valid)
            self.assertFalse(result.brow_active)

    def test_smoothing_hysteresis_and_loss_do_not_bridge_users(self):
        signal=BrowSignal(VisionSettings(brow_threshold=.45))
        self.assertFalse(signal.apply(observed(0.,score=.1)).brow_active)
        self.assertFalse(signal.apply(observed(.05,score=.9)).brow_active)
        for i in range(1,20):result=signal.apply(observed(.05+i*.1,score=.8))
        self.assertTrue(result.brow_active)
        signal.apply(Observation(2.1))
        result=signal.apply(observed(2.2,score=.1))
        self.assertFalse(result.brow_active)

    def test_calibration_uses_personal_positive_separation_and_rejects_mixed_users(self):
        settings=VisionSettings(baseline=.1,frown_baseline=.7,baseline_noise=.02)
        self.assertEqual(settings.recommended_brow_threshold,.4)
        calibration=BrowCalibration()
        for i in range(10):calibration.add(observed(i*.2,score=.1))
        for i in range(10):
            result=calibration.add(replace(observed(2+i*.2,score=.8),primary_id=2))
        self.assertIsNone(result)
        self.assertTrue(all(v==.8 for v in calibration.samples))

    def test_feedback_pauses_are_independent(self):
        gate=ReminderGate(clock=lambda:100.)
        gate.apply('paper','head_down')
        self.assertTrue(gate.head_paused);self.assertFalse(gate.care_paused)
        gate.apply('thinking','care');self.assertTrue(gate.care_paused)
        gate.reset_round();self.assertFalse(gate.head_paused);self.assertFalse(gate.care_paused)


class BehaviorIntervalTests(unittest.TestCase):
    def setUp(self):
        self.settings=VisionSettings(phone_seconds=3,care_seconds=2,presence_seconds=5)
        self.tracker=BehaviorTracker(self.settings)

    def test_long_phone_action_is_one_id_even_when_reminder_is_muted(self):
        events=[]
        for i in range(81):events+=self.tracker.update(observed(i*.25,phone=True))
        events+=self.tracker.flush()
        phone=[e for e in events if e['type']=='phone']
        self.assertEqual(len({e['id'] for e in phone}),1)
        self.assertEqual(phone[-1]['status'],'closed')
        self.assertEqual(phone[-1]['duration'],20.)
        self.assertIn('+00:00',phone[-1]['started_at'])

    def test_missing_face_alone_is_unknown_not_away(self):
        self.tracker.update(observed(0.))
        for i in range(1,81):self.tracker.update(Observation(i*.25))
        self.assertEqual(self.tracker.state,'unknown')

    def test_associated_torso_keeps_presence_when_side_face_disappears(self):
        self.tracker.update(observed(0.))
        o=Observation(.25,persons=(PERSON,),person_fresh=True,face_state='uncertain')
        self.tracker.update(o)
        self.assertEqual(self.tracker.state,'present')

    def test_body_anchor_expires_and_cannot_be_reused_after_capture_gap(self):
        self.tracker.update(observed(0.))
        for i in range(1,30):
            self.tracker.update(Observation(i*.25,persons=(PERSON,),person_fresh=True,face_state='uncertain'))
        self.assertEqual(self.tracker.state,'unknown')
        self.tracker.update(observed(8.))
        self.tracker.update(Observation(20.,persons=(PERSON,),person_fresh=True,face_state='uncertain'))
        self.assertEqual(self.tracker.state,'unknown')

    def test_body_after_confirmed_absence_requires_reliable_face_reacquisition(self):
        self.tracker.update(observed(0.))
        for i in range(1,26):self.tracker.update(Observation(i*.25,person_fresh=True,face_state='uncertain'))
        self.assertEqual(self.tracker.state,'away')
        self.tracker.update(Observation(6.5,persons=(PERSON,),person_fresh=True,face_state='uncertain'))
        self.assertEqual(self.tracker.state,'unknown')
        self.tracker.update(observed(6.75))
        self.assertEqual(self.tracker.state,'present')

    def test_absence_requires_prior_person_anchor_and_fresh_repeated_negative(self):
        self.tracker.update(observed(0.))
        for i in range(1,26):
            self.tracker.update(Observation(i*.25,person_fresh=True,face_state='uncertain'))
        self.assertEqual(self.tracker.state,'away')
        self.tracker.update(Observation(6.5,person_fresh=True,frame_ok=False))
        self.assertEqual(self.tracker.state,'unknown')

    def test_capture_gap_closes_intervals_and_does_not_count_gap(self):
        events=[]
        for start in (0.,12.):
            for i in range(17):events+=self.tracker.update(observed(start+i*.25,phone=True))
        events+=self.tracker.flush()
        closed=[e for e in events if e['type']=='phone' and e['status']=='closed']
        self.assertEqual(len(closed),2)
        self.assertEqual(sum(e['duration'] for e in closed),8.)

    def test_workstation_intervals_share_boundaries_but_stop_at_capture_gaps(self):
        self.tracker.update(observed(0.))
        events = []
        for index in range(1, 25):
            events += self.tracker.update(Observation(index * .25, person_fresh=True))
        events += self.tracker.update(observed(6.25))
        events += self.tracker.update(observed(10.))
        closed = [event for event in events if event['status'] == 'closed']

        self.assertEqual([event['type'] for event in closed], ['presence', 'unknown', 'away', 'presence'])
        self.assertEqual([event['duration'] for event in closed], [.25, 5., 1., 0.])
        for left, right in zip(closed, closed[1:]):
            self.assertEqual(left['ended_at'], right['started_at'])
        self.assertNotEqual(closed[-1]['ended_at'], self.tracker.flush()[-1]['started_at'])

    def test_unchanged_sample_time_is_not_counted_again(self):
        self.tracker.update(observed(0.,phone=True))
        self.tracker.update(observed(.5,phone=True))
        for _ in range(50):self.tracker.update(observed(.5,phone=True))
        self.assertAlmostEqual(self.tracker.segments['phone']['duration'],.5)

    def test_brief_unknown_keeps_id_but_does_not_count_unknown_or_first_recovery_interval(self):
        for i in range(17):self.tracker.update(observed(i*.25,phone=True))
        identifier=self.tracker.event_id('phone')
        self.tracker.update(replace(observed(4.25,phone=True),phone_fresh=False))
        self.tracker.update(observed(4.5,phone=True))
        self.assertEqual(self.tracker.event_id('phone'),identifier)
        self.assertEqual(self.tracker.segments['phone']['duration'],4.)
        self.tracker.update(observed(4.75,phone=True))
        self.assertEqual(self.tracker.segments['phone']['duration'],4.25)

    def test_long_unknown_closes_phone_without_counting_occlusion(self):
        for i in range(17):self.tracker.update(observed(i*.25,phone=True))
        events=[]
        for i in range(1,8):events+=self.tracker.update(replace(observed(4+i*.25),phone_fresh=False))
        closed=[e for e in events if e['type']=='phone' and e['status']=='closed']
        self.assertEqual(len(closed),1)
        self.assertEqual(closed[0]['duration'],4.)

    def test_short_action_is_not_committed_and_unknown_ends_valid_action(self):
        events=[]
        for i in range(5):events+=self.tracker.update(observed(i*.25,phone=True))
        events+=self.tracker.update(Observation(1.25))
        self.assertFalse(any(e['type']=='phone' for e in events))

    def test_pause_flushes_and_new_round_can_reset(self):
        for i in range(17):self.tracker.update(observed(i*.25,phone=True))
        events=self.tracker.update(observed(4.25),active=False)
        self.assertTrue(any(e['type']=='phone' and e['status']=='closed' for e in events))
        self.tracker.reset()
        self.assertEqual(self.tracker.segments,{})


class VisionUpgradeTests(unittest.TestCase):
    def test_retired_model_choices_do_not_override_or_discard_current_controls(self):
        active = VisionSettings(phone_seconds=19,learning_mode='paper',neutral_pitch=12.,
                                neutral_shoulder_y=.55,neutral_shoulder_width=.28,
                                neutral_face_width=.14,focus_only=False,record_behaviors=False)
        for old in ('yolo26_mediapipe','yolo11_rtmpose','yolov8s','yolo26_rtmpose_semiuhpe',
                    'yolo26_rtmpose',None,{},'unknown'):
            with self.subTest(old=old):
                settings = VisionSettings.from_dict(dict(active.as_dict(),model_profile=old,
                                                          neutral_head_pitch=-80.))
                self.assertEqual(settings,active)
                self.assertNotIn('model_profile', settings.as_dict())
                self.assertNotIn('neutral_head_pitch', settings.as_dict())
                self.assertFalse(head_down(observed(0.,pitch=12.), settings))
                self.assertTrue(head_down(observed(1.,pitch=34.), settings))

    def test_face_pitch_requires_fresh_calibration_and_valid_primary_face(self):
        settings = VisionSettings.from_dict({'neutral_head_pitch':10.})
        view = replace(observed(1.,pitch=34.),asynchronous=True)
        self.assertIsNone(head_down(view,settings))
        settings.neutral_pitch=12.
        self.assertTrue(head_down(view,settings))
        self.assertIsNone(head_down(view.freshened(3.), settings))
        self.assertIsNone(head_down(observed(1.,pitch=34.,yaw=85.),settings))
        self.assertIsNone(head_down(observed(1.,pitch=34.,quality=False),settings))

    def test_phone_near_hand_accepts_wrist_skeleton_fallback_when_hands_occluded(self):
        phone = Box(.46, .58, .56, .74, .62)
        body = [(0., 0., 0.)] * 17
        body[7] = (.38, .58, .85)   # left elbow
        body[9] = (.48, .64, .82)   # left wrist overlapping phone
        obs = Observation(1.0, phones=(phone,), hands=(), body_points=tuple(body), eyes_down=0.45)
        self.assertTrue(obs.phone_near_hand)
        # Far wrist with no hand landmarks does not trigger false positive
        body_far = [(0., 0., 0.)] * 17
        body_far[9] = (.12, .80, .90)
        obs_far = Observation(1.0, phones=(phone,), hands=(), body_points=tuple(body_far), eyes_down=0.45)
        self.assertFalse(obs_far.phone_near_hand)

    def test_slouch_and_too_close_posture_cues_accumulate_and_trigger_care(self):
        from study_pet.state_estimator import MultimodalStateEstimator
        from study_pet.vision_behavior import VisualCueTracker

        settings = VisionSettings(neutral_yaw=0.0, neutral_pitch=0.0,
                                  neutral_shoulder_y=0.52, neutral_shoulder_width=0.25,
                                  neutral_face_width=0.14)
        cue_tracker = VisualCueTracker(settings)
        estimator = MultimodalStateEstimator(settings)

        # Simulate sustained desk slouching (shoulders dropped +0.11 below calibrated 0.52)
        body_slouch = [(0., 0., 0.)] * 17
        body_slouch[5] = (.38, .63, .90)
        body_slouch[6] = (.63, .63, .90)
        person = Box(.25, .20, .75, .95, .95)
        slouch_events = []
        last_est = None
        for i in range(36):
            t = 10.0 + i * 0.5
            # Even when face drops out of view while lying on desk, single-person shoulders keep tracking
            obs = Observation(t, faces=(), face_features=(), persons=(person,), person_fresh=True,
                              body_points=tuple(body_slouch), frame_ok=True)
            snap = cue_tracker.update(obs)
            last_est = estimator.evaluate(t, focus_active=True, presence='present', visual=snap)
            if last_est.feedback_event is not None:
                slouch_events.append(last_est.feedback_event)
        self.assertGreaterEqual(snap.slouch_seconds, 12.0)
        self.assertEqual(last_est.distracted_level, 2)
        self.assertEqual(len(slouch_events), 1)
        self.assertIn('趴', slouch_events[0].text)

        # Simulate sustained leaning too close to screen (face width 1.45x, shoulder width 1.30x)
        cue_tracker2 = VisualCueTracker(settings)
        estimator2 = MultimodalStateEstimator(settings)
        body_close = [(0., 0., 0.)] * 17
        body_close[5] = (.32, .52, .90)
        body_close[6] = (.65, .52, .90)  # width 0.33 vs 0.25 = 1.32x
        big_face = Box(.38, .15, .59, .45)  # width 0.21 vs 0.14 = 1.50x
        feat = FaceFeatures(big_face, (('browDownLeft', .05), ('browDownRight', .05)),
                            yaw=0.0, pitch=0.0, roll=0.0, quality_ok=True)
        close_events = []
        last_close = None
        for i in range(48):
            t = 100.0 + i * 0.5
            obs = Observation(t, faces=(big_face,), face_features=(feat,), persons=(person,), person_fresh=True,
                              body_points=tuple(body_close), frame_ok=True, face_state='single', primary_face=0, primary_id=1)
            snap = cue_tracker2.update(obs)
            last_close = estimator2.evaluate(t, focus_active=True, presence='present', visual=snap)
            if last_close.feedback_event is not None:
                close_events.append(last_close.feedback_event)
        self.assertGreaterEqual(snap.too_close_seconds, 18.0)
        self.assertEqual(last_close.distracted_level, 2)
        self.assertEqual(len(close_events), 1)
        self.assertIn('近', close_events[0].text)


if __name__=='__main__':unittest.main()

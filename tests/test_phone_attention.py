"""No camera or network. Simulated gaze targets, timing and packaged CPU models."""
from dataclasses import replace
import hashlib
import json
import math
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from study_pet.perception import Box, FaceFeatures, Observation, PhoneAttention, ReminderPolicy, VisionSettings
from study_pet.person_tracking import scope_interaction
from study_pet.phone_attention import (PhoneAttentionEngine, PhoneUseWindow, decide, gaze_metrics,
                                       near_ear, FEATURES, FUSION_FILE, GAZE_FILE, PUC_FILE)
from study_pet.vision import MODEL_DIR
from study_pet.vision_behavior import BehaviorTracker
from study_pet.vision_pipeline import LatestFrames, ParallelAnalysis, ObjectResult
from study_pet.vision_config import DETECTOR_FILE, RTMPOSE_FILE
from tools.evaluate_phone_use import Trial, summarize
from tools.train_phone_fusion import read_splits

PHONE = Box(.44, .73, .57, .90, .93)
FACE = Box(.36, .12, .64, .40)
PERSON = Box(.2, .04, .8, .71)
HAND = tuple((.45 + .02 * (i % 4), .75 + .025 * (i // 4)) for i in range(21))
FRAME = np.full((240, 320, 3), (1, 120, 250), dtype=np.uint8)


def observation(t=1., **kwargs):
    feature = FaceFeatures(FACE, yaw=2., pitch=18.)
    base = Observation(t, (PHONE,), (), (FACE,), phone_timestamp=t,
                       persons=(PERSON,), person_state='tracked', person_fresh=True, primary_person=0,
                       face_features=(feature,), primary_face=0, face_state='single', primary_id=7)
    return replace(base, **kwargs)


def decision(t, active=True, reason='looking', **kwargs):
    return replace(PhoneAttention(t, 7, active, reason, PHONE), **kwargs)


def engine_with_gaze(x=.5, y=.83, in_frame=.95):
    engine = PhoneAttentionEngine.__new__(PhoneAttentionEngine)
    engine.gaze, engine.puc, engine.fusion = Mock(), Mock(), Mock()
    engine.fusion.run.return_value = (np.array([[.03, .97]], np.float32),)
    heat = np.zeros((1, 64, 64), np.float32)
    heat[0, int(y * 64), int(x * 64)] = .85
    engine.gaze.run.return_value = (heat, np.array([in_frame], np.float32))
    engine.puc.run.return_value = (np.array([[.01, .96, .02]], np.float32),)
    return engine


class PhoneAttentionTests(unittest.TestCase):
    def test_input_conventions_differ_and_contact_is_not_required(self):
        model = engine_with_gaze()
        result = model.analyze(FRAME, scope_interaction(observation()))
        self.assertTrue(result.active)
        self.assertEqual(result.reason, 'looking')
        model.puc.run.assert_not_called()
        inp = model.gaze.run.call_args.args[1]
        self.assertEqual(inp['image_bgr'].shape, (1, 3, 640, 640))
        np.testing.assert_array_equal(inp['image_bgr'][0, :, 0, 0], [1, 120, 250])
        self.assertEqual(inp['bboxes_x1y1x2y2'].shape, (1, 1, 4))
        result = model.analyze(FRAME, observation(hands=(HAND,)))
        self.assertEqual(result.reason, 'held')
        inp = model.puc.run.call_args.args[1]['images']
        self.assertEqual(inp.shape, (1, 3, 48, 48))
        np.testing.assert_allclose(inp[0, :, 0, 0], np.array([250, 120, 1]) / 255)

    def test_holding_but_reading_or_looking_offscreen_is_negative(self):
        o = observation(hands=(HAND,))
        for model in [engine_with_gaze(.22, .75), engine_with_gaze(in_frame=.1)]:
            self.assertFalse(model.analyze(FRAME, o).active)
        self.assertTrue(o.phone_near_hand)
        self.assertIsNone(o.phone_in_use)

    def test_gaze_up_conflicts_with_phone_below_even_when_contact_and_scene_agree(self):
        feature = FaceFeatures(FACE, (('eyeLookUpLeft',.51), ('eyeLookUpRight',.52)), pitch=10., yaw=0.)
        o = observation(hands=(HAND,), face_features=(feature,))
        model = engine_with_gaze()
        result = model.analyze(FRAME, o)
        self.assertEqual((result.active, result.reason), (None, 'conflict'))
        bowed = replace(o, face_features=(replace(feature,pitch=32.),))
        self.assertTrue(model.analyze(FRAME, bowed).active)

    def test_phone_at_ear_overrides_gaze(self):
        phone = Box(.63, .16, .70, .36, .97)
        self.assertTrue(near_ear(phone, FACE, ()))
        result = engine_with_gaze(.66, .26).analyze(FRAME, observation(phones=(phone,)))
        self.assertEqual((result.active, result.reason), (False, 'ear'))

    def test_separate_phone_at_eye_level_and_extreme_side_angle(self):
        phone = Box(.72, .16, .80, .34, .9)
        self.assertFalse(near_ear(phone, FACE, ()))
        model = engine_with_gaze(.75, .22)
        o = observation(phones=(phone,))
        self.assertTrue(model.analyze(FRAME, o).active)
        side = replace(o, face_features=(FaceFeatures(FACE, yaw=65., pitch=5.),))
        result = model.analyze(FRAME, side)
        self.assertEqual((result.active, result.reason), (None, 'side'))

    def test_desk_extension_does_not_assign_a_peers_phone_or_projection(self):
        self.assertEqual(scope_interaction(observation()).phones, (PHONE,))
        o = observation(persons=(PERSON, Box(.77, .11, .92, .53)), projected_phones=(PHONE,))
        self.assertEqual(scope_interaction(o).phones, ())
        self.assertEqual(scope_interaction(o).projected_phones, ())
        other = Box(.23, .32, .30, .45)
        o = observation(persons=(PERSON, Box(.22, .24, .32, .51)), phones=(other,), projected_phones=(other,))
        self.assertFalse(scope_interaction(o).phones)
        self.assertFalse(scope_interaction(o).projected_phones)

    def test_overlap_with_background_passer_requires_primary_wrist_and_contact(self):
        owner, passer = Box(.20,.08,.90,.99), Box(.10,.20,.49,.99)
        phone = Box(.31,.63,.40,.68)
        hand = ((.46,.83),(.32,.64),(.33,.65),(.36,.65),(.37,.66))
        o = observation(persons=(owner, passer), phones=(phone,), hands=(hand,))
        self.assertFalse(scope_interaction(o).phones)
        far = ((0., 0., 0.),)*9 + ((.77,.81,.75),)
        self.assertFalse(scope_interaction(replace(o, body_points=far)).phones)
        close = far[:9] + ((.48,.82,.75),)
        self.assertEqual(scope_interaction(replace(o, body_points=close)).phones, (phone,))
        self.assertFalse(scope_interaction(replace(o, body_points=close, hands=())).phones)

    def test_secondary_or_unrelated_hand_does_not_strengthen_other_phone(self):
        other = Box(.23, .71, .33, .83, .94)
        result = engine_with_gaze(.25, .75).analyze(FRAME, observation(phones=(PHONE, other), hands=(HAND,)))
        self.assertEqual(result.target, other)
        self.assertTrue(result.active)
        self.assertIsNone(result.holding)
        o = observation(persons=(PERSON, Box(.1, .2, .38, .95)), phones=(other,))
        self.assertFalse(scope_interaction(o).phones)

    def test_poor_visibility_no_inference_and_no_nan_promotion(self):
        model = engine_with_gaze()
        for o in [observation(frame_ok=False), observation(phone_fresh=False),
                  observation(face_features=(FaceFeatures(FACE, quality_ok=False),)),
                  observation(face_state='uncertain'), observation(face_fresh=False)]:
            self.assertIsNone(model.analyze(FRAME, o).active)
        model.gaze.run.assert_not_called()
        model.gaze.run.return_value[0][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.analyze(FRAME, observation())

    def test_flat_heatmap_and_marginal_alignment_cannot_trigger(self):
        _, peak, alignment, _ = gaze_metrics(np.zeros((64, 64)), PHONE)
        self.assertEqual((peak, alignment), (0., 0.))
        sample = next(engine_with_gaze().measure(FRAME, observation()))
        self.assertEqual(len(sample.features()), len(FEATURES))
        self.assertIsNone(decide(replace(sample, peak=.02), .99)[0])
        self.assertIsNone(decide(replace(sample, alignment=.66), .99)[0])
        self.assertIsNone(decide(sample, float('nan'))[0])

    def test_distinct_captures_only_reset_on_change_or_long_gap(self):
        window = PhoneUseWindow()
        for _ in range(30):
            self.assertIsNone(window.update(decision(1.)).active)
        self.assertIsNone(window.update(decision(1.2)).active)
        self.assertTrue(window.update(decision(1.5)).active)
        self.assertIsNone(window.update(decision(1.7, None, 'occluded', target=None)).active)
        self.assertTrue(window.update(decision(1.9)).active)
        self.assertIsNone(window.update(decision(2.1, owner=8)).active)
        self.assertIsNone(window.update(decision(3.5, owner=8)).active)
        self.assertIsNone(window.update(decision(3.8, owner=8)).active)
        self.assertTrue(window.update(decision(4.1, owner=8)).active)
        self.assertIsNone(window.update(decision(4.3, target=Box(.12,.4,.19,.58), owner=8)).active)

    def test_projection_cannot_transfer_confirmation_to_a_second_phone(self):
        window = PhoneUseWindow()
        for t in (1., 1.25, 1.5):
            confirmed = window.update(decision(t))
        self.assertTrue(confirmed.active)
        window.update(decision(1.75, None, 'occluded', target=None))
        other = Box(.18, .66, .30, .85)
        self.assertIsNone(window.update(decision(2., target=other)).active)
        self.assertIsNone(observation(phones=(other,), phone_attention=decision(1.)).phone_in_use)

    def test_expired_wrong_owner_or_missing_input_never_counts(self):
        current = observation(phone_attention=decision(1.), asynchronous=True)
        self.assertTrue(current.freshened(1.2).phone_in_use)
        for o in (current.freshened(2.), replace(current, timestamp=2.),
                  replace(current, timestamp=.95), replace(current, primary_id=8),
                  replace(current, phones=()), replace(current, phone_fresh=False),
                  replace(current, frame_ok=False)):
            self.assertIsNone(o.phone_in_use)

    def test_reminders_and_logs_use_the_same_signal_not_hand_presence(self):
        for active in (True, False, None):
            settings = VisionSettings(phone_seconds=3)
            tracker, policy = BehaviorTracker(settings), ReminderPolicy(settings)
            events, logs = [], []
            for n in range(17):
                t = 1. + n * .25
                o = observation(t, hands=() if active else (HAND,), phone_attention=decision(t, active))
                event = policy.update(o, focus_active=True)
                if event:
                    events.append(event.kind)
                logs.extend(tracker.update(o))
            logs.extend(tracker.flush())
            phones = [x for x in logs if x['type'] == 'phone']
            self.assertEqual(events, ['phone'] if active else [])
            self.assertEqual(bool(phones), bool(active))
            if active:
                self.assertEqual(phones[-1]['duration'], 4.)
                self.assertIn('视线', phones[-1]['evidence']['basis'])

    def test_repeated_face_ticks_do_not_extend_or_finish_a_phone_event(self):
        settings = VisionSettings(phone_seconds=3)
        tracker, policy = BehaviorTracker(settings), ReminderPolicy(settings)
        for n in range(32):
            now = round(1. + n * .1, 2)
            stamp = round(1. + (n//4) * .4, 2)
            o = observation(now, phone_attention=decision(stamp))
            self.assertIsNone(policy.update(o, focus_active=True))
            self.assertFalse(any(x['type']=='phone' for x in tracker.update(o)))
        self.assertAlmostEqual(policy.phone_duration, 2.8)
        self.assertAlmostEqual(tracker.segments['phone']['duration'], 2.8)
        o = observation(4.2, phone_attention=decision(4.2))
        self.assertEqual(policy.update(o, focus_active=True).kind, 'phone')
        event, = (e for e in tracker.update(o) if e['type']=='phone')
        self.assertAlmostEqual(event['duration'], 3.2)

    def test_video_evaluator_counts_unknown_positives_as_misses(self):
        rows = []
        for expected, active in ((True, True),(True, None),(False, True),(False, False)):
            trial = Trial(3)
            trial.started, trial.ended = 1., 6.
            for i in range(20):
                t = 1. + i*.25
                trial.observe(observation(t, phone_attention=decision(t, active)), t-1.)
            rows.append(trial.result(expected))
        self.assertEqual(rows[0]['first_reminder_s'], 3.)
        self.assertEqual(rows[1]['unknown_share'], 1.)
        self.assertEqual(summarize(rows), dict(tp=1, fp=1, fn=1, tn=1,
            precision=.5, recall=.5, false_positive_rate=.5))
        self.assertIsNone(summarize([rows[1]])['precision'])

    def test_pending_results_cannot_change_owner_or_target(self):
        pipeline = ParallelAnalysis(LatestFrames(), None, None, threading.Event(), Mock(), attention=Mock())
        for result in (None, decision(.1), decision(1.1), decision(1., owner=9),
                       decision(1., target=Box(.15,.71,.26,.83))):
            self.assertIsNone(pipeline.attach_attention(observation(), result).phone_in_use)
        self.assertIsNone(pipeline.attach_attention(
            observation(phones=(), projected_phones=(PHONE,)), decision(1.)).phone_in_use)
        self.assertTrue(pipeline.attach_attention(observation(), decision(.9)).phone_in_use)

    def test_worker_ignores_stale_or_unrelated_landmarks_then_disables_only_failed_module(self):
        engine = Mock()
        engine.analyze.side_effect = ValueError('broken model')
        pipeline = ParallelAnalysis(LatestFrames(), None, None, threading.Event(), Mock(), attention=engine)
        t = threading.Thread(target=pipeline.attention_loop, daemon=True)
        pipeline.threads.append(t)
        t.start()
        try:
            for i, o in enumerate((observation(.4), observation(1.2, primary_id=2), observation(1.4))):
                stamp = 1 + i*.2
                res = ObjectResult(stamp, (PHONE,), 10., 5., (PERSON,), 0, 'tracked', 7, (), 0.)
                with self.assertLogs(level='ERROR') if i==2 else self.subTest(i=i):
                    with pipeline._attention_ready:
                        pipeline.phone_result = res
                        pipeline._attention_job = (FRAME, res, o)
                        pipeline._attention_ready.notify()
                    deadline = time.monotonic() + 2.
                    while time.monotonic() < deadline and pipeline.attention is not None:
                        if pipeline.attention_result and pipeline.attention_result.timestamp == stamp:
                            break
                        time.sleep(.005)
                    if i < 2:
                        self.assertEqual(pipeline.attention_result.reason, 'face')
                        engine.analyze.assert_not_called()
                    else:
                        self.assertIsNone(pipeline.attention)
                        self.assertFalse(pipeline.stop.is_set())
                        self.assertEqual(pipeline.attach_attention(o, None).phone_attention.reason, 'model')
        finally:
            self.assertTrue(pipeline.close())

    def test_packaged_onnx_contract(self):
        model = PhoneAttentionEngine(MODEL_DIR)
        sample = next(model.measure(FRAME, observation(hands=(HAND,))))
        self.assertTrue(all(math.isfinite(value) for value in sample.features()))
        self.assertEqual(len(sample.features()), len(FEATURES))
        self.assertIsNotNone(sample.holding)
        self.assertFalse(model.classify(sample)[0])
        model.gaze = engine_with_gaze().gaze
        self.assertTrue(model.analyze(FRAME, observation()).active)
        model.gaze = engine_with_gaze(.1, .7).gaze
        self.assertFalse(model.analyze(FRAME, observation(hands=(HAND,))).active)

    def test_missing_or_mismatched_fusion_cannot_enable_rules_only(self):
        with patch('study_pet.phone_attention.session', side_effect=[Mock(), Mock(), FileNotFoundError()]):
            with self.assertRaises(FileNotFoundError):
                PhoneAttentionEngine(MODEL_DIR)
        with patch('study_pet.phone_attention.session', return_value=Mock()):
            with self.assertRaises(ValueError):
                PhoneAttentionEngine(MODEL_DIR)

    def test_assets_are_identified_packaged_and_training_groups_are_separate(self):
        records = {item['file']:item for item in json.loads((MODEL_DIR/'manifest.json').read_text())}
        root = MODEL_DIR.parents[1]
        spec = (root/'Momo.spec').read_text(encoding='utf-8')
        vision = {DETECTOR_FILE, RTMPOSE_FILE, GAZE_FILE, PUC_FILE, FUSION_FILE,
                  'face_landmarker.task', 'hand_landmarker.task'}
        self.assertEqual(DETECTOR_FILE, 'phone_yolo26s.onnx')
        self.assertEqual(RTMPOSE_FILE, 'rtmpose_s_body7.onnx')
        self.assertEqual(set(records), vision | {'yamnet.tflite','surround-sigh.onnx'})
        for name in records:
            self.assertIn(name, spec)
            self.assertEqual(hashlib.sha256((MODEL_DIR/name).read_bytes()).hexdigest(), records[name]['sha256'])
        train, test = read_splits(root/'tools'/'phone_fusion_samples.csv')
        for features, labels, ears in (train, test):
            self.assertEqual(features.shape, (len(labels), len(FEATURES)))
            self.assertEqual(len(ears),len(labels))

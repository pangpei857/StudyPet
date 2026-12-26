from dataclasses import replace
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch
import numpy as np
from study_pet.audio_sensing import NVVGate, NVVDetector, vocal_envelope
from study_pet.care_reflection import ImplicitCueContext
from study_pet.perception import Box, FaceFeatures, Observation, VisionSettings
from study_pet.vision_behavior import VisualCueTracker
from study_pet.chat_core import build_messages


class NVVTests(TestCase):
    def test_impulse_playback_competition_and_dedup(self):
        x = np.zeros(16000, np.float32)
        x[500:520] = .7
        self.assertFalse(vocal_envelope(x, 16000))
        gate = NVVGate()
        for i, (name, kind) in enumerate([('Sneeze','sneeze'), ('Cough','cough'),
                                          ('Throat clearing','cough'), ('Laughter','laughter')]):
            scores = {name: .70}
            t = i*10
            self.assertIsNone(gate.observe(scores, t, acoustic_ok=False))
            self.assertIsNone(gate.observe(scores, t, acoustic_ok=True, playback_active=True))
            self.assertIsNone(gate.observe(dict(scores, Typing=.65), t, acoustic_ok=True))
            self.assertEqual(gate.observe(scores, t, acoustic_ok=True).kind, kind)
            self.assertIsNone(gate.observe(scores, t+.5, acoustic_ok=True))

    def test_onnx_hot_swap_and_yamnet_fallback(self):
        x = np.random.default_rng(3).normal(0,.05,16000).astype(np.float32)
        yam = Mock()
        yam.scores.return_value = {'Sneeze':.9}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'model.onnx'
            detector = NVVDetector(path, yam)
            self.assertEqual(detector.detect(x, 16000, 0).kind, 'sneeze')
            path.write_bytes(b'mock')
            with patch('onnxruntime.InferenceSession') as load:
                load.return_value.get_inputs.return_value = [Mock(shape=[1,16000])]
                load.return_value.run.return_value = [np.array([[[0.,.1,.93,.05]]])]
                self.assertEqual(detector.detect(x,16000,10).kind, 'cough')
            path.unlink()
            self.assertEqual(detector.detect(x,16000,20).source, 'yamnet')

    def test_smile_visibility_and_quality(self):
        tracker = VisualCueTracker(VisionSettings())
        box = Box(.2,.1,.5,.5)
        face = FaceFeatures(box,(('mouthSmileLeft',.9),('mouthSmileRight',0.)),yaw=0.,pitch=0.,
                            left_visibility=1.,right_visibility=.1)
        obs = Observation(0, faces=(box,), face_features=(face,), primary_face=0,
                          primary_id=1, face_state='single')
        tracker.update(obs)
        cue = tracker.update(replace(obs, timestamp=.6))
        self.assertEqual((cue.smile_score, cue.smile_seconds), (.9,.6))
        invalid = tracker.update(replace(obs,timestamp=.8,frame_ok=False))
        self.assertEqual(invalid.smile_seconds, 0.)

    def test_context_no_unverified_laugh_and_rolling_window(self):
        ctx = ImplicitCueContext()
        ctx.observe('laughter',0,playback=True)
        self.assertFalse(ctx.prompt(0))
        ctx.observe('laughter',2,smile=True)
        self.assertFalse(ctx.observe('cough',10))
        self.assertTrue(ctx.observe('cough',130))
        self.assertFalse(ctx.observe('cough',251))
        self.assertTrue(ctx.observe('sneeze',260))
        prompt = ctx.prompt(300)
        self.assertIn('笑声',build_messages([], '问题', {'implicit_cues':prompt})[0]['content'])
        self.assertNotIn('笑声',build_messages([], '任务', {'implicit_cues':prompt}, 'plan')[0]['content'])
        self.assertFalse(ctx.prompt(1161))

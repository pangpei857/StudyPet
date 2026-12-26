from queue import Queue
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtWidgets import QApplication

from study_pet.camera import VisionController
from study_pet.vision_config import DETECTOR_FILE, RTMPOSE_FILE
from study_pet.vision_worker import camera_choices, capture_loop, run_analysis


APP = QApplication.instance() or QApplication([])


class LocalQueue(Queue):
    def cancel_join_thread(self):
        pass

    def close(self):
        pass


class FakeProcess:
    def __init__(self, *, args, kwargs, **other):
        self.endpoint = args[2:4]
        self.native_format = kwargs['native_format']
        self.alive = False

    def start(self):
        self.alive = True

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.alive = False

    def join(self, timeout):
        pass

    def close(self):
        pass


class CameraStartupTests(unittest.TestCase):
    def setUp(self):
        self.controller = VisionController()
        self.controller.context = SimpleNamespace(Queue=LocalQueue, Event=Event, Process=FakeProcess)
        self.now = 100.
        clock = patch('study_pet.camera.time.monotonic', side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        self.addCleanup(self.controller.shutdown)
        self.frame = {'type': 'frame', 'width': 2, 'height': 2, 'rgb': bytes(12)}

    def test_capture_opens_only_after_first_frame_even_if_models_claim_ready(self):
        c = self.controller
        c.start(0, 700)
        c.queue.put({'type': 'ready', 'text': '识别就绪'})
        c.poll()
        self.assertEqual(c.state, 'starting')
        frames = []
        c.frame_ready.connect(frames.append)
        c.preview_queue.put(self.frame)
        c.poll()
        self.assertEqual(c.state, 'running')
        self.assertEqual(frames, [self.frame])

    def test_first_frame_displays_while_analysis_is_loading(self):
        c = self.controller
        frames = []
        c.frame_ready.connect(frames.append)
        c.start(3, 700)
        c.preview_queue.put(self.frame)
        c.poll()
        self.assertEqual(c.state, 'previewing')
        self.assertTrue(c.active)
        self.assertEqual(frames, [self.frame])
        c.queue.put({'type': 'ready', 'text': '识别就绪'})
        c.poll()
        self.assertEqual(c.state, 'running')

    def test_stalled_camera_falls_back_after_releasing_original_worker(self):
        c = self.controller
        c.start(1, 700, alternatives=[(4, 1400)])
        original = c.process
        self.now += c.FIRST_CAMERA_FRAME_TIMEOUT + 1
        c.poll()
        self.assertEqual(c.state, 'starting')
        c.poll()
        self.assertFalse(original.alive)
        self.assertEqual(c.process.endpoint, (4, 1400))
        self.assertTrue(c.process.native_format)
        self.now += c.FIRST_CAMERA_FRAME_TIMEOUT + 1
        c.poll()
        c.poll()
        self.assertEqual(c.state, 'error')
        self.assertIn('首帧', c.message)
        self.assertIsNone(c.process)

    def test_stop_cancels_the_pending_fallback(self):
        c = self.controller
        c.start(1, 700, alternatives=[(4, 1400)])
        self.now += c.FIRST_CAMERA_FRAME_TIMEOUT + 1
        c.poll()
        c.stop()
        self.now += c.STOP_GRACE + 1
        c.poll()
        self.assertEqual(c.state, 'off')
        self.assertIsNone(c.process)

    def test_matching_camera_paths_does_not_mix_identical_names(self):
        def device(index, backend, instance, interface):
            return SimpleNamespace(index=index, backend=backend, name='USB Camera',
                path='\\\\?\\usb#vid_1234&pid_5678#'+instance+'#{'+interface+'}\\global')

        choices = camera_choices([
            device(0, 700, 'A', 'one'), device(1, 700, 'B', 'one'),
            device(7, 1400, 'B', 'two'), device(4, 1400, 'A', 'two'),
        ])
        self.assertEqual([item['alternatives'] for item in choices], [[(4, 1400)], [(7, 1400)]])

    def test_only_resized_frames_need_a_separate_source_for_phone_crops(self):
        for height, width in ((960,1280), (480,640)):
            with self.subTest(resolution=(width,height)):
                original = np.zeros((height,width,3),dtype=np.uint8)
                cap = Mock()
                cap.get.return_value = 30.
                cap.read.side_effect = ((True, original), (False, None))
                output, previews, stop = LocalQueue(), LocalQueue(), Event()
                with (patch('cv2.VideoCapture', return_value=cap),
                      patch('study_pet.vision_worker.Thread') as analysis):
                    analysis.return_value.start.side_effect = lambda: analysis.call_args.kwargs['args'][-1].set()
                    capture_loop(output, stop, 'fixture.avi', preview_output=previews)

                latest = analysis.call_args.kwargs['args'][0].frame
                self.assertEqual(latest.image.shape, (min(720,height), min(960,width), 3))
                self.assertIs(latest.original_image, original if width > 960 else None)
                preview = previews.get_nowait()
                self.assertEqual((preview['width'],preview['height']), (min(960,width),min(720,height)))
                cap.release.assert_called_once()

    def test_missing_required_model_names_the_file_and_stops_without_fallback(self):
        for missing in (DETECTOR_FILE, RTMPOSE_FILE):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as tmp:
                output, stop, ready = LocalQueue(), Event(), Event()
                stop.wait = Mock(side_effect=AssertionError('Missing model must fail before wait'))
                # Simulate the presence of the detector only for the pose failure.
                with (patch('study_pet.vision.MODEL_DIR', Path(tmp)),
                      patch('study_pet.vision.VisionEngine') as face,
                      patch('study_pet.vision_pipeline.ParallelAnalysis') as pipeline,
                      patch('study_pet.vision_worker.logging.exception')):
                    if missing == RTMPOSE_FILE:
                        with patch('study_pet.vision.PhoneDetector') as detector:
                            run_analysis(None, stop, output, '视频测试', ready=ready)
                            detector.assert_called_once()
                    else:
                        run_analysis(None, stop, output, '视频测试', ready=ready)
                    error = output.get_nowait()
                    self.assertEqual(error['type'], 'error')
                    self.assertIn(missing, error['text'])
                    self.assertTrue(stop.is_set())
                    self.assertFalse(ready.is_set())
                    self.assertTrue(output.empty())
                    pipeline.assert_not_called()
                    face.return_value.close.assert_called_once()

    def test_unavailable_attention_never_substitutes_a_hand_only_classifier(self):
        output, stop, ready = LocalQueue(), Event(), Event()
        stop.wait = Mock(side_effect=stop.set)
        with (patch('study_pet.vision.VisionEngine') as face,
              patch('study_pet.vision.PhoneDetector') as detector,
              patch('study_pet.body_pose.RTMPoseBody') as pose,
              patch('study_pet.phone_attention.PhoneAttentionEngine', side_effect=FileNotFoundError),
              patch('study_pet.vision_pipeline.ParallelAnalysis') as pipeline,
              patch('study_pet.vision_worker.logging.exception')):
            run_analysis(None, stop, output, '视频测试', ready=ready)
            detector.assert_called_once()
            self.assertEqual(pose.call_args.args[0].name, RTMPOSE_FILE)
            self.assertIs(pipeline.call_args.kwargs['body'], pose.return_value)
            self.assertIsNone(pipeline.call_args.kwargs['attention'])
            self.assertTrue(ready.is_set())
            status = output.get_nowait()
            self.assertEqual(status['type'], 'ready')
            self.assertIn('已暂停手机判断', status['text'])
            self.assertIn('YOLO26s + RTMPose-s', status['text'])
            face.return_value.close.assert_called_once()
            pose.return_value.close.assert_called_once()

import threading
import time
import unittest
from unittest.mock import Mock, patch
from math import floor

import numpy as np

from study_pet.perception import Box,FaceFeatures,Observation
from study_pet.vision import PhoneDetector
from study_pet.vision_pipeline import CapturedFrame,LatestFrames,ObjectResult,ParallelAnalysis,PhoneTemporalSmoother


class PipelineTests(unittest.TestCase):
    def test_capture_overwrites_busy_consumers_backlog(self):
        frames=LatestFrames();stop=threading.Event()
        for number in range(100):frames.publish(number,float(number))
        frame=frames.next(0,stop)
        self.assertEqual((frame.sequence,frame.image,frame.timestamp),(100,99,99.))
        stop.set();self.assertIsNone(frames.next(0,stop))

    def test_slow_phone_does_not_block_face_or_replay_old_capture_frames(self):
        entered=threading.Event();release=threading.Event();stop=threading.Event()
        frames=LatestFrames();observations=[];feature_inputs=[]
        class Features:
            def analyze_features(self,image,timestamp):
                feature_inputs.append(image)
                return None,Observation(timestamp)
        class Phone:
            def detect(self,image):
                entered.set();release.wait(2.)
                return ()
        pipeline=ParallelAnalysis(frames,Features(),Phone(),stop,observations.append)
        try:
            pipeline.start();frames.publish(0,time.monotonic())
            self.assertTrue(entered.wait(1.))
            deadline=time.monotonic()+.5;number=0
            while time.monotonic()<deadline:
                number+=1;frames.publish(number,time.monotonic());time.sleep(.01)
            self.assertGreaterEqual(len(observations),4)
            self.assertFalse(release.is_set())
            self.assertGreater(feature_inputs[-1],number//2)
            self.assertTrue(all(item['type']=='observation' for item in observations))
            self.assertTrue(all(not item['observation'].phone_fresh for item in observations))
        finally:
            release.set();self.assertTrue(pipeline.close())

    def test_detector_failure_stops_the_pipeline_and_reports_error(self):
        stop=threading.Event();frames=LatestFrames();messages=[]
        class Features:
            def analyze_features(self,image,timestamp):raise RuntimeError('test detector failure')
        class Phone:
            def detect(self,image):return ()
        pipeline=ParallelAnalysis(frames,Features(),Phone(),stop,messages.append)
        try:
            with self.assertLogs(level='ERROR'):
                pipeline.start();frames.publish(None,time.monotonic())
                self.assertTrue(stop.wait(1.))
            self.assertEqual([item['type'] for item in messages],['error'])
        finally:self.assertTrue(pipeline.close())

    def test_body_receives_the_same_single_person_frame_and_expires_with_it(self):
        person = Box(.2,.15,.8,.88,.94)
        pose = tuple((.5,.5,.9) for _ in range(17))
        image = np.full((80, 100, 3), 90, dtype=np.uint8)
        original = object()
        estimator = Mock()
        estimator.estimate.return_value = pose
        for people in ((person,), (person, person)):
            with self.subTest(people=len(people)):
                detector = PhoneDetector.__new__(PhoneDetector)
                detector._detect_frame = Mock(return_value=((), people))
                detector.slice_phones = True
                detector.slice_budget = None
                detector._phones_with_slice = Mock(return_value=())
                stop = Mock()
                stop.is_set.side_effect = (False, False, True) if len(people)==1 else (False, True)
                frames = Mock()
                frames.next.return_value = CapturedFrame(1,10.,image,original if len(people)==1 else None)
                estimator.reset_mock()
                pipeline = ParallelAnalysis(frames,None,detector,stop,Mock(),body=estimator)
                pipeline.phone_loop()
                detector._detect_frame.assert_called_once_with(image)
                if len(people) == 1:
                    detector._phones_with_slice.assert_called_once_with(original, person, ())
                    estimator.estimate.assert_called_once_with(image,person)
                    self.assertEqual(pipeline.phone_result.body_points,pose)
                else:
                    detector._phones_with_slice.assert_not_called()
                    estimator.estimate.assert_not_called()
                    self.assertEqual(pipeline.phone_result.body_points,())
        observation = Observation(10.1,phone_timestamp=10.,asynchronous=True,
                                  person_fresh=True,persons=(person,),body_points=pose)
        self.assertEqual(observation.freshened(10.2).body_points,pose)
        self.assertEqual(observation.freshened(11.).body_points,())

    def test_face_resolution_receives_merged_three_hz_phone_results(self):
        stop=threading.Event();output=[]
        class Clock:
            value=0.
            def monotonic(self):return self.value
        clock=Clock()
        def device(t):
            shift=min(.05,max(0.,t-.8)*.05)
            return Box(.45+shift,.45,.70+shift,.9,.9)
        class Frames:
            sequence=0
            def next(self,after,event):
                if self.sequence>=41:event.set();return None
                t=round(self.sequence*.1,2);self.sequence+=1;clock.value=t+.02
                stamp=max(0.,floor((t-.14)*3)/3)
                pipeline.phone_result=ObjectResult(stamp,(device(stamp),),140.,3.,None,None,None,None,(),0.)
                main=Box(.25,.05,.65,.4);p=device(t)
                faces=(main,Box(p.x1+.02,.47,p.x1+.07,.53)) if t>=.8 else (main,)
                features=tuple(FaceFeatures(b,(('browDownLeft',.1 if j==0 else .99),
                    ('browDownRight',.1 if j==0 else .99))) for j,b in enumerate(faces))
                return CapturedFrame(self.sequence,t,Observation(t,faces=faces,face_features=features))
        class Features:
            def analyze_features(self,image,timestamp):return None,image
        class Stop:
            def is_set(self):return stop.is_set()
            def set(self):stop.set()
            def wait(self,delay):pass
        pipeline=ParallelAnalysis(Frames(),Features(),None,Stop(),output.append)
        with patch('study_pet.vision_pipeline.time',clock):pipeline.face_loop()
        resolved=[item['observation'] for item in output if item['observation'].filtered_faces]
        self.assertTrue(resolved)
        self.assertTrue(all(o.has_primary and o.primary_face==0 and o.brow_score==.1 for o in resolved))
        self.assertTrue(all(o.phone_timestamp is not None and o.phone_fresh for o in resolved))

    def test_larger_passerby_does_not_take_over_pose_or_phone_slice(self):
        owner = Box(.05, .05, .40, .85)
        passer = Box(.50, .01, .99, .99)
        image = np.full((90, 160, 3), 100, np.uint8)
        detector = PhoneDetector.__new__(PhoneDetector)
        detector._detect_frame = Mock(side_effect=[((), (owner,)), ((), (passer, owner))])
        detector.slice_phones = True
        detector.slice_budget = None
        detector._phones_with_slice = Mock(return_value=())
        pose = Mock()
        stop = threading.Event()
        frames = Mock()
        captures = iter([CapturedFrame(1, 1., image), CapturedFrame(2, 1.33, image)])
        def next_frame(after, event):
            capture = next(captures, None)
            if capture is None:
                event.set()
            return capture
        frames.next.side_effect = next_frame
        pipeline = ParallelAnalysis(frames, None, detector, stop, Mock(), body=pose)
        with patch.object(stop, 'wait'):
            pipeline.phone_loop()
        self.assertEqual([args[0][1] for args in pose.estimate.call_args_list], [owner, owner])
        self.assertEqual([args[0][1] for args in detector._phones_with_slice.call_args_list], [owner, owner])
        self.assertEqual(pipeline.phone_result.primary_person, 1)

    def test_phone_temporal_smoother_bridges_single_dropout_and_expires_after_two(self):
        smoother = PhoneTemporalSmoother()
        p1 = Box(.40, .50, .52, .72, .80)
        p2 = Box(.41, .51, .53, .73, .82)
        out1 = smoother.update((p1,), 1.0)
        self.assertEqual(len(out1), 1)
        out2 = smoother.update((p2,), 1.33)
        self.assertEqual(len(out2), 1)
        # Single missed frame after 2 hits is bridged cleanly
        out3 = smoother.update((), 1.66)
        self.assertEqual(len(out3), 1)
        self.assertAlmostEqual(out3[0].score, 0.82 * 0.9, places=3)
        # Second consecutive miss expires the held phone immediately
        out4 = smoother.update((), 2.00)
        self.assertEqual(out4, ())


    def test_relock_event_resets_primary_session_and_locks_new_user(self):
        owner = Box(.05, .10, .42, .95)
        other = Box(.55, .10, .92, .95)
        image = np.full((100, 160, 3), 100, np.uint8)
        detector = PhoneDetector.__new__(PhoneDetector)
        detector._detect_frame = Mock(side_effect=[((), (owner,)), ((), (other,))])
        detector.slice_phones = False
        detector.slice_budget = None
        stop = threading.Event()
        relock = threading.Event()
        frames = Mock()
        captures = iter([CapturedFrame(1, 1., image), CapturedFrame(2, 1.4, image)])
        seen = []

        def next_frame(after, event):
            capture = next(captures, None)
            if capture is None:
                event.set()
                return None
            if capture.sequence == 2:
                relock.set()
            return capture

        frames.next.side_effect = next_frame
        pipeline = ParallelAnalysis(frames, None, detector, stop, Mock(), relock=relock)
        original_wait = stop.wait

        def record_wait(delay):
            seen.append((pipeline.phone_result.primary_id, pipeline.phone_result.primary_person))
            return False

        with patch.object(stop, 'wait', side_effect=record_wait):
            pipeline.phone_loop()
        self.assertEqual(seen, [(1, 0), (2, 0)])
        self.assertFalse(relock.is_set())


if __name__=='__main__':unittest.main()

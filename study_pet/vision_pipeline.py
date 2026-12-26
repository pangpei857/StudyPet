"""Latest-frame scheduling. No Qt or camera access."""
from collections import deque
from dataclasses import dataclass, replace
import logging
import threading
import time

from .face_tracking import PrimaryFaceTracker, center
from .perception import Box, PhoneAttention
from .person_tracking import PrimaryPersonTracker, scope_interaction


OBJECT_INTERVAL_SECONDS = 1 / 3


def _box_iou(a, b):
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0., ix2 - ix1) * max(0., iy2 - iy1)
    if inter <= 0.:
        return 0.
    area_a = max(0., a.x2 - a.x1) * max(0., a.y2 - a.y1)
    area_b = max(0., b.x2 - b.x1) * max(0., b.y2 - b.y1)
    return inter / max(1e-6, area_a + area_b - inter)


class PhoneTemporalSmoother:
    """Smooth phone boxes across 3 Hz ticks and bridge single-frame detection flicker."""

    MAX_HOLD_SECONDS = 0.55

    def __init__(self):
        self._tracks = []  # list of {'box': Box, 'hits': int, 'missed': int, 'last_seen': float}

    def update(self, phones, timestamp):
        self._tracks = [t for t in self._tracks if 0 < timestamp - t['last_seen'] <= .85]
        matched_tracks = set()
        next_tracks = []
        output = []
        for phone in phones:
            best_idx = None
            best_iou = 0.0
            for idx, track in enumerate(self._tracks):
                if idx in matched_tracks:
                    continue
                iou = _box_iou(phone, track['box'])
                if iou >= 0.25 and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx is not None:
                matched_tracks.add(best_idx)
                prev = self._tracks[best_idx]
                pb = prev['box']
                smoothed = Box(
                    0.7 * phone.x1 + 0.3 * pb.x1,
                    0.7 * phone.y1 + 0.3 * pb.y1,
                    0.7 * phone.x2 + 0.3 * pb.x2,
                    0.7 * phone.y2 + 0.3 * pb.y2,
                    phone.score,
                )
                track = {'box': smoothed, 'hits': min(3, prev['hits'] + 1), 'missed': 0, 'last_seen': timestamp}
            else:
                smoothed = phone
                track = {'box': smoothed, 'hits': 1, 'missed': 0, 'last_seen': timestamp}
            next_tracks.append(track)
            output.append(smoothed)
        # Bridge at most one dropped tick for tracks already seen in >= 2 consecutive frames.
        for idx, track in enumerate(self._tracks):
            if idx in matched_tracks:
                continue
            if track['hits'] >= 2 and track['missed'] < 1 and 0. <= timestamp - track['last_seen'] <= self.MAX_HOLD_SECONDS:
                held = Box(track['box'].x1, track['box'].y1, track['box'].x2, track['box'].y2, track['box'].score * 0.9)
                next_tracks.append({'box': held, 'hits': track['hits'], 'missed': track['missed'] + 1, 'last_seen': track['last_seen']})
                output.append(held)
        self._tracks = next_tracks
        return tuple(output)


@dataclass(frozen=True)
class CapturedFrame:
    sequence: int
    timestamp: float
    image: object
    original_image: object | None = None


@dataclass(frozen=True)
class ObjectResult:
    timestamp: float
    phones: tuple
    elapsed_ms: float
    fps: float
    persons: tuple | None
    primary_person: int | None
    person_state: str | None
    primary_id: int | None
    body_points: tuple
    body_ms: float
    torso_colours: object | None = None
    hand_roi: Box | None = None
    projected: tuple = ()


class LatestFrames:
    """One shared frame, overwritten by capture while inference is busy."""
    def __init__(self):
        self.condition=threading.Condition();self.frame=None;self.sequence=0

    def publish(self,image,timestamp,*,original_image=None):
        with self.condition:
            self.sequence+=1
            self.frame=CapturedFrame(self.sequence,timestamp,image,original_image)
            self.condition.notify_all()

    def next(self,after,stop):
        with self.condition:
            self.condition.wait_for(lambda:stop.is_set() or
                (self.frame is not None and self.frame.sequence>after),timeout=.1)
            if stop.is_set() or self.frame is None or self.frame.sequence<=after:return None
            return self.frame

    def wake(self):
        with self.condition:self.condition.notify_all()


class RateMeter:
    def __init__(self):self.previous=None;self.value=0.

    def tick(self,now):
        if self.previous is not None and now>self.previous:
            current=1/(now-self.previous)
            self.value=current if not self.value else .8*self.value+.2*current
        self.previous=now
        return self.value


class ParallelAnalysis:
    """Independent face/hand, object/body and gaze workers. No inference backlog."""
    def __init__(self,frames,features,phone,stop,emit,*,body=None,relock=None,attention=None):
        self.frames=frames;self.features=features;self.phone=phone
        self.stop=stop;self.emit=emit;self.phone_lock=threading.Lock()
        self.phone_result=None;self.threads=[]
        self._hand_reference=None
        self.body = body
        self.relock = relock
        self.attention = attention
        self.attention_result = None
        self._face_refs = deque(maxlen=8)
        self._attention_ready = threading.Condition(self.phone_lock)
        self._attention_job = None

    def start(self):
        jobs = [('vision-face-hand', self.face_loop), ('vision-phone', self.phone_loop)]
        if self.attention is not None:
            jobs.append(('vision-attention', self.attention_loop))
        for name,target in jobs:
            thread=threading.Thread(target=self.guard,args=(target,),name=name,daemon=True)
            self.threads.append(thread);thread.start()

    def guard(self,target):
        try:target()
        except Exception:
            logging.exception('Local analysis thread failed')
            self.emit({'type':'error','text':'识别模块运行中断，请关闭后重新开启摄像头。'})
            self.stop.set();self.frames.wake()

    def remember_hands(self, observation):
        """Consume only landmarks already scoped to the tracked primary user."""
        o = observation
        reference = None
        if (o.frame_ok and o.primary_body is not None and o.primary_id is not None
                and o.user_state not in {'multiple','uncertain'}):
            points = tuple((sum(x for x,y in hand)/len(hand),sum(y for x,y in hand)/len(hand))
                           for hand in o.hands if hand and o.face_fresh)
            stamp = o.timestamp
            if not points and o.person_fresh and o.phone_timestamp is not None:
                points = tuple((x,y) for x,y,score in o.body_points[9:11] if score >= .5)
                stamp = o.phone_timestamp
            if points:
                reference = (stamp,o.primary_id,points)
        with self.phone_lock:
            self._hand_reference = reference

    def hand_points(self, now, owner):
        with self.phone_lock:
            ref = self._hand_reference
        return ref[2] if ref and ref[1]==owner and 0 <= now-ref[0] <= .65 else ()

    def attention_loop(self):
        from .phone_attention import PhoneUseWindow
        window = PhoneUseWindow()
        while not self.stop.is_set():
            with self._attention_ready:
                self._attention_ready.wait_for(lambda: self._attention_job is not None or self.stop.is_set(), .2)
                if self.stop.is_set():
                    return
                job, self._attention_job = self._attention_job, None
                if job is None:
                    continue
                image, objects, faces = job
            if objects.primary_person is None or objects.primary_id is None:
                sample = PhoneAttention(objects.timestamp, objects.primary_id, None, 'owner')
            elif not objects.phones:
                sample = PhoneAttention(objects.timestamp, objects.primary_id,
                                        None if objects.projected else False,
                                        'occluded' if objects.projected else 'no_phone')
            elif (faces is None or not faces.has_primary or faces.primary_id != objects.primary_id
                  or abs(faces.timestamp - objects.timestamp) > .16
                  or not objects.persons[objects.primary_person].contains(
                      *center(faces.faces[faces.primary_face]), .04)):
                sample = PhoneAttention(objects.timestamp, objects.primary_id, None, 'face')
            else:
                # Use the original YOLO frame, never the latest preview. Re-scope
                # the nearest head/hand landmarks to this frame's owner and pose.
                o = scope_interaction(replace(faces, timestamp=objects.timestamp,
                    phones=objects.phones, phone_timestamp=objects.timestamp, phone_fresh=True,
                    persons=objects.persons, primary_person=objects.primary_person,
                    person_state=objects.person_state, person_fresh=True, body_points=objects.body_points))
                try:
                    sample = self.attention.analyze(image, o)
                except Exception:
                    logging.exception('Phone attention unavailable, other vision signals remain active')
                    with self.phone_lock:
                        self.attention = None
                        self._attention_job = None
                        self.attention_result = None
                    return
            del image, job
            with self.phone_lock:
                if self.phone_result is not None and self.phone_result.primary_id == objects.primary_id:
                    self.attention_result = window.update(sample)

    def attach_attention(self, o, result):
        if self.attention is None:
            reason = 'model'
        elif not o.has_primary or not o.frame_ok:
            reason = 'owner'
        elif not o.phone_fresh:
            reason = 'stale'
        elif o.unassigned_phone:
            reason = 'unassigned'
        elif not o.phones:
            reason = 'occluded' if o.projected_phones else 'no_phone'
        elif o.primary_features is None or not o.primary_features.gaze_visible:
            reason = 'face'
        elif (result is None or result.owner != o.primary_id
              or not 0 <= o.timestamp - result.timestamp <= .8
              or result.reason in {'no_phone','occluded','owner','unassigned'}
              or (result.target and not any(p.same_device(result.target) for p in o.phones))):
            reason = 'pending'
        else:
            return replace(o, phone_attention=result)
        return replace(o, phone_attention=PhoneAttention(o.timestamp, o.primary_id,
                       False if reason == 'no_phone' else None, reason))

    def phone_loop(self):
        sequence=0;rate=RateMeter();smoother=PhoneTemporalSmoother()
        tracker = PrimaryPersonTracker()
        session_id = 1
        while not self.stop.is_set():
            frame=self.frames.next(sequence,self.stop)
            if frame is None:continue
            if self.relock is not None and self.relock.is_set():
                self.relock.clear()
                tracker = PrimaryPersonTracker()
                smoother = PhoneTemporalSmoother()
                session_id += 1
                with self.phone_lock:
                    self.phone_result=None
                    self._hand_reference=None
                    self._face_refs.clear()
                    self._attention_job = self.attention_result = None
            sequence=frame.sequence;started=time.monotonic()
            state = primary = None
            if hasattr(self.phone,'detect_objects'):
                def select_person(persons, tracker=tracker, frame=frame):
                    nonlocal state, primary
                    state, primary = tracker.update(frame.image, persons, frame.timestamp)
                    return persons[primary] if primary is not None else None

                points = self.hand_points(frame.timestamp,session_id)
                options = {'hand_points':points} if points else {}
                phones, persons = self.phone.detect_objects(frame.image, original_image=frame.original_image,
                                                            select_person=select_person, **options)
            else:phones,persons=self.phone.detect(frame.image),None
            measured = phones
            smoothed = smoother.update(phones, frame.timestamp)
            phones, projected = smoothed[:len(measured)], smoothed[len(measured):]
            object_finished = time.monotonic()
            body_points, body_ms = (), 0.
            if self.body is not None and primary is not None and not self.stop.is_set():
                body_points = self.body.estimate(frame.image, persons[primary])
                body_ms = (time.monotonic() - object_finished) * 1000
            result = ObjectResult(frame.timestamp, phones, (object_finished-started)*1000,
                                  rate.tick(started), persons, primary, state,
                                  session_id if tracker.box is not None else None, body_points, body_ms, tracker.colours,
                                  getattr(self.phone,'hand_roi',None), projected)
            with self._attention_ready:
                self.phone_result=result
                if self.attention is not None:
                    faces = min(self._face_refs, key=lambda o: abs(o.timestamp-frame.timestamp), default=None)
                    self._attention_job = (frame.image, replace(result, phones=measured), faces)
                    self._attention_ready.notify()
            interval = .2 if self.attention is not None and (phones or projected) else OBJECT_INTERVAL_SECONDS
            self.stop.wait(max(0.,interval-(time.monotonic()-started)))

    def face_loop(self):
        sequence=0;rate=RateMeter();tracker=PrimaryFaceTracker()
        while not self.stop.is_set():
            frame=self.frames.next(sequence,self.stop)
            if frame is None:continue
            sequence=frame.sequence;started=time.monotonic()
            with self.phone_lock:
                phone=self.phone_result
                attention=self.attention_result
            if phone is not None and phone.timestamp > frame.timestamp:
                phone = None
            values={'asynchronous':True,'face_fps':rate.tick(started),'phone_fresh':phone is not None}
            if hasattr(self.phone, 'detect_objects'):
                values['person_state'] = 'waiting'
            if phone is not None:
                values.update(phone_timestamp=phone.timestamp, phones=phone.phones,
                              phone_ms=phone.elapsed_ms, phone_fps=phone.fps,hand_roi=phone.hand_roi,
                              projected_phones=phone.projected)
                if phone.persons is not None:
                    values.update(persons=phone.persons, person_fresh=True, person_state=phone.person_state,
                                  primary_person=phone.primary_person, primary_id=phone.primary_id,
                                  body_points=phone.body_points, body_ms=phone.body_ms)
            if (phone is not None and phone.primary_person is not None
                    and 0 <= frame.timestamp - phone.timestamp <= PrimaryPersonTracker.MAX_GAP):
                # Keep the locked primary body alive between 3 Hz object updates
                # so face tracking continues smoothly; old phones and pose still expire.
                values['torso_verified'] = True
            # Always feed the consistent full frame to MediaPipe RunningMode.VIDEO
            # so internal video tracking never resets from jittering person crops.
            _,observation=self.features.analyze_features(frame.image,frame.timestamp)
            observation=replace(observation,**values).freshened(time.monotonic())
            observation=tracker.update(observation)
            if observation.person_state is not None:
                if self.attention is not None:
                    with self.phone_lock:
                        self._face_refs.append(observation)
                observation = scope_interaction(observation)
                self.remember_hands(observation)
                observation = self.attach_attention(observation, attention)
            if not self.stop.is_set():self.emit({'type':'observation','observation':observation})
            self.stop.wait(max(0.,1/15-(time.monotonic()-started)))

    def close(self):
        self.stop.set();self.frames.wake()
        with self._attention_ready:
            self._attention_job = None
            self._attention_ready.notify_all()
        for thread in self.threads:thread.join(1.)
        return not any(thread.is_alive() for thread in self.threads)

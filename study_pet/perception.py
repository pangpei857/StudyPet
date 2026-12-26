"""Media-free observations and conservative, time-based companion feedback."""
from dataclasses import dataclass, replace
import math
import statistics
import time


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0

    def contains(self, x, y, margin=0.0):
        return self.x1-margin <= x <= self.x2+margin and self.y1-margin <= y <= self.y2+margin

    def same_device(self, other):
        """Associate a raw and a smoothed phone box despite minor hand movement."""
        from .face_tracking import area, overlap, valid
        if other is None or not valid(self) or not valid(other):
            return False
        a, b = area(self), area(other)
        return .28 <= a / b <= 3.6 and overlap(self, other) >= .30 * min(a, b)

    def touches_hand(self, hand):
        margin = min(.055, max(.018, (self.x2 - self.x1) * .2))
        return sum(self.contains(x, y, margin) for x, y in hand) >= 3


@dataclass(frozen=True)
class FaceFeatures:
    """Scores remain paired with their own face; never average across users."""
    box: Box
    blendshapes: tuple[tuple[str, float], ...] = ()
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    quality_ok: bool = True
    quality_reason: str = ''
    brow_geometry: float | None = None
    left_visibility: float = 1.
    right_visibility: float = 1.

    def _weighted_pair(self, left_name: str, right_name: str) -> float:
        values = dict(self.blendshapes)
        l_val = values.get(left_name, 0.0)
        r_val = values.get(right_name, 0.0)
        if not (math.isfinite(l_val) and math.isfinite(r_val)):
            return 0.0
        l_val = max(0.0, min(1.0, l_val))
        r_val = max(0.0, min(1.0, r_val))
        left = max(0.0, self.left_visibility)
        right = max(0.0, self.right_visibility)
        if min(left, right) < max(left, right) * 0.45:
            return l_val if left > right else r_val
        return (l_val * left + r_val * right) / max(0.001, left + right)

    @property
    def brow_valid(self):
        values=dict(self.blendshapes)
        return all(name in values and math.isfinite(values[name]) and 0<=values[name]<=1
            for name in ('browDownLeft','browDownRight'))

    @property
    def brow_score(self):
        if not self.brow_valid:return 0.
        # A side camera compresses the far eye/brow; don't average a hidden
        # brow as if it had the same reliability as the visible one.
        return self._weighted_pair('browDownLeft', 'browDownRight')

    @property
    def eyes_down(self):
        return self._weighted_pair('eyeLookDownLeft', 'eyeLookDownRight')

    @property
    def eyes_up(self):
        return self._weighted_pair('eyeLookUpLeft', 'eyeLookUpRight')

    @property
    def brow_inner_up(self) -> float:
        value = dict(self.blendshapes).get('browInnerUp', 0.0)
        return max(0.0, min(1.0, value)) if math.isfinite(value) else 0.0

    @property
    def eye_squint(self) -> float:
        return self._weighted_pair('eyeSquintLeft', 'eyeSquintRight')

    @property
    def smile_score(self) -> float:
        return self._weighted_pair('mouthSmileLeft', 'mouthSmileRight') if self.quality_ok else 0.

    @property
    def mouth_press(self) -> float:
        values = dict(self.blendshapes)
        press = self._weighted_pair('mouthPressLeft', 'mouthPressRight')
        pucker = values.get('mouthPucker', 0.0)
        pucker = max(0.0, min(1.0, pucker)) if math.isfinite(pucker) else 0.0
        return max(press, 0.75 * pucker)

    @property
    def confusion_expression(self) -> float:
        """Composite non-emotional facial tension cue (brow + squint + lip press)."""
        frown = self.brow_score
        inner = self.brow_inner_up
        squint = self.eye_squint
        mouth = self.mouth_press
        score = 0.52 * frown + 0.26 * inner + 0.10 * squint + 0.16 * mouth
        if inner >= 0.32 and (frown >= 0.18 or mouth >= 0.25):
            score += 0.10
        return max(0.0, min(1.0, score))

    @property
    def eye_blink(self) -> float:
        return self._weighted_pair('eyeBlinkLeft', 'eyeBlinkRight')

    @property
    def gaze_visible(self) -> bool:
        # Looking down can also narrow the eyelids. Suppress strong blinks
        # only when the down-looking cue does not explain that appearance.
        return self.quality_ok and not (self.eye_blink > .75 and self.eyes_down < .55)

    @property
    def jaw_open(self) -> float:
        value = dict(self.blendshapes).get('jawOpen', 0.0)
        return max(0.0, min(1.0, value)) if math.isfinite(value) else 0.0

    @property
    def gaze_off_center(self) -> float:
        values = dict(self.blendshapes)
        left_h = max(values.get('eyeLookInLeft', 0.0), values.get('eyeLookOutLeft', 0.0))
        right_h = max(values.get('eyeLookInRight', 0.0), values.get('eyeLookOutRight', 0.0))
        left = max(0.0, self.left_visibility)
        right = max(0.0, self.right_visibility)
        if min(left, right) < max(left, right) * 0.45:
            horiz = left_h if left > right else right_h
        else:
            horiz = (left_h * left + right_h * right) / max(0.001, left + right)
        up = (values.get('eyeLookUpLeft', 0.0) + values.get('eyeLookUpRight', 0.0)) / 2.0
        best = max(horiz, up)
        return max(0.0, min(1.0, best)) if math.isfinite(best) else 0.0


@dataclass(frozen=True)
class PhoneAttention:
    """One independently sampled decision. No pixels, maps or biometric templates."""
    timestamp: float
    owner: int | None
    active: bool | None
    reason: str
    target: Box | None = None
    gaze_point: tuple[float, float] | None = None
    alignment: float | None = None
    in_frame: float | None = None
    holding: float | None = None
    elapsed_ms: float = 0.


@dataclass(frozen=True)
class Observation:
    timestamp: float
    phones: tuple[Box, ...] = ()
    hands: tuple[tuple[tuple[float, float], ...], ...] = ()
    faces: tuple[Box, ...] = ()
    brow_score: float = 0.0
    eyes_down: float = 0.0
    inference_ms: float = 0.0
    phone_timestamp: float | None = None
    face_ms: float = 0.0
    hand_ms: float = 0.0
    phone_ms: float = 0.0
    face_fps: float = 0.0
    phone_fps: float = 0.0
    asynchronous: bool = False
    face_fresh: bool = True
    phone_fresh: bool = True
    face_features: tuple[FaceFeatures, ...] = ()
    primary_face: int | None = None
    primary_id: int | None = None
    face_state: str | None = None
    face_reason: str = ''
    filtered_faces: tuple[int, ...] = ()
    brow_valid: bool = True
    persons: tuple[Box, ...] = ()
    person_fresh: bool = False
    frame_ok: bool = True
    brow_active: bool | None = None
    body_points: tuple[tuple[float, float, float], ...] = ()
    body_ms: float = 0.0
    person_state: str | None = None
    primary_person: int | None = None
    torso_verified: bool = False
    hand_roi: Box | None = None
    phone_attention: PhoneAttention | None = None
    projected_phones: tuple[Box, ...] = ()
    unassigned_phone: bool = False

    @property
    def primary_body(self):
        if ((self.person_fresh or self.torso_verified) and self.person_state == 'tracked' and self.primary_person is not None
                and 0 <= self.primary_person < len(self.persons)):
            return self.persons[self.primary_person]
        return None

    @property
    def user_state(self):
        if self.face_state is not None:return self.face_state
        # Older/offline observations have no tracker metadata. Stay conservative.
        return 'single' if len(self.faces)==1 else 'multiple' if self.faces else 'absent'

    @property
    def has_primary(self):
        return (self.face_fresh and self.user_state=='single' and
            (self.person_state is None or self.primary_body is not None) and
            (len(self.faces)==1 if self.face_state is None else
             self.primary_face is not None and 0<=self.primary_face<len(self.faces)))

    @property
    def primary_features(self):
        index=self.primary_face if self.face_state is not None else 0
        return (self.face_features[index] if self.has_primary and index is not None
            and 0<=index<len(self.face_features) and self.face_features[index].box==self.faces[index] else None)

    @property
    def brow_reliable(self):
        feature=self.primary_features
        return self.has_primary and self.brow_valid and (feature is None or feature.quality_ok)

    def freshened(self, now):
        """Never reuse old detections as evidence on a newer preview frame."""
        if not self.asynchronous:return self
        face_fresh=self.face_fresh and 0<=now-self.timestamp<=.75
        phone_fresh=(self.phone_fresh and self.phone_timestamp is not None
            and 0<=now-self.phone_timestamp<=.95
            and abs(self.timestamp-self.phone_timestamp)<=.85)
        attention = self.phone_attention
        if attention is not None and (not face_fresh or not phone_fresh
                or not 0 <= now - attention.timestamp <= .80):
            attention = PhoneAttention(self.timestamp, self.primary_id, None, 'stale')
        return replace(self,face_fresh=face_fresh,phone_fresh=phone_fresh,phone_attention=attention,
            person_fresh=self.person_fresh and phone_fresh,
            torso_verified=self.torso_verified and face_fresh and self.frame_ok,
            body_points=self.body_points if self.person_fresh and phone_fresh and self.frame_ok else (),
            brow_valid=self.brow_valid and face_fresh,
            brow_score=self.brow_score if face_fresh else 0.,
            eyes_down=self.eyes_down if face_fresh else 0.)

    @property
    def phone_in_use(self) -> bool | None:
        """Shared tri-state signal for reminders, behavior logging and the panel."""
        if not (self.has_primary and self.frame_ok and self.phone_fresh):
            return None
        attention = self.phone_attention
        if attention is None:
            return None
        if attention.owner != self.primary_id or not 0 <= self.timestamp - attention.timestamp <= .80:
            return None
        if attention.active:
            if not any(phone.same_device(attention.target) for phone in self.phones):
                return None
            feature = self.primary_features
            if feature is None or not feature.gaze_visible:
                return None
        return attention.active

    def phone_tick(self, previous):
        """Return capture time and elapsed evidence, or no step for a reused result."""
        if self.phone_attention is None:
            return self.timestamp, None
        stamp = self.phone_attention.timestamp
        if previous is None:
            return stamp, 0.
        if stamp <= previous:
            return stamp, None
        elapsed = stamp - previous
        return stamp, elapsed if elapsed <= .8 else 0.

    @property
    def phone_near_hand(self):
        # Primary path: several hand landmarks next to a phone; a phone on the desk
        # alone is insufficient. Secondary path: when MediaPipe hands are occluded
        # while holding a phone, use confident COCO wrist keypoints (9/10) plus
        # downward gaze or direct wrist overlap.
        if not self.frame_ok or not self.face_fresh or not self.phone_fresh or not self.phones:
            return False
        for phone in self.phones:
            if any(phone.touches_hand(hand) for hand in self.hands):
                return True
        if len(self.body_points) >= 11:
            looking_down = self.eyes_down >= 0.35
            for elbow_idx, wrist_idx in ((7, 9), (8, 10)):
                wx, wy, wscore = self.body_points[wrist_idx]
                if wscore < 0.40:
                    continue
                points = [(wx, wy)]
                ex, ey, escore = self.body_points[elbow_idx]
                if escore >= 0.40:
                    points.append((wx + 0.25 * (wx - ex), wy + 0.25 * (wy - ey)))
                for phone in self.phones:
                    direct_margin = 0.03
                    if phone.score >= 0.50 and phone.contains(wx, wy, direct_margin):
                        return True
                    wrist_margin = min(0.08, max(0.035, (phone.x2 - phone.x1) * 0.35))
                    if looking_down and any(phone.contains(px, py, wrist_margin) for px, py in points):
                        return True
        return False

    @property
    def hand_near_face(self) -> bool:
        """Detect chin-resting / forehead-touching / head-scratching without a phone."""
        if not self.frame_ok or not self.face_fresh or not self.has_primary or not self.hands:
            return False
        if self.phone_fresh and self.phone_near_hand:
            return False
        index = self.primary_face if self.face_state is not None else 0
        if index is None or not 0 <= index < len(self.faces):
            return False
        face = self.faces[index]
        fw = max(0.02, face.x2 - face.x1)
        fh = max(0.02, face.y2 - face.y1)
        region = Box(
            face.x1 - 0.35 * fw,
            face.y1 - 0.15 * fh,
            face.x2 + 0.35 * fw,
            face.y2 + 0.32 * fh,
        )
        for hand in self.hands:
            if sum(region.contains(x, y) for x, y in hand) >= 3:
                return True
        return False


@dataclass
class VisionSettings:
    phone_enabled: bool = True
    care_enabled: bool = True
    focus_only: bool = True
    phone_seconds: int = 12
    care_seconds: int = 5
    cooldown_seconds: int = 120
    brow_threshold: float = .45
    baseline: float | None = None
    frown_baseline: float | None = None
    neutral_geometry: float | None = None
    frown_geometry: float | None = None
    neutral_yaw: float | None = None
    neutral_pitch: float | None = None
    neutral_roll: float | None = None
    neutral_shoulder_y: float | None = None
    neutral_shoulder_width: float | None = None
    neutral_face_width: float | None = None
    baseline_noise: float = 0.
    head_enabled: bool = True
    head_seconds: int = 30
    learning_mode: str = 'mixed'
    presence_seconds: int = 12
    record_behaviors: bool = True
    confused_enabled: bool = True
    distracted_enabled: bool = True

    @classmethod
    def from_dict(cls,data):
        data=data if isinstance(data,dict) else {}
        result=cls()
        for key in ('phone_enabled','care_enabled','focus_only','head_enabled','record_behaviors',
                    'confused_enabled','distracted_enabled'):
            if isinstance(data.get(key),bool):setattr(result,key,data[key])
        for key,lo,hi in (('phone_seconds',3,60),('care_seconds',2,30),('cooldown_seconds',30,600),('head_seconds',10,180),('presence_seconds',5,60)):
            value=data.get(key)
            if type(value) in (int,float) and math.isfinite(value):setattr(result,key,max(lo,min(hi,int(value))))
        for key,lo,hi in (('brow_threshold',.10,.95),('baseline',0.,1.),('frown_baseline',0.,1.),
            ('neutral_geometry',0.,3.),('frown_geometry',0.,3.),('neutral_yaw',-90.,90.),
            ('neutral_pitch',-90.,90.),('neutral_roll',-90.,90.),
            ('neutral_shoulder_y',0.,1.),
            ('neutral_shoulder_width',.02,1.),('neutral_face_width',.02,1.),('baseline_noise',0.,1.)):
            value=data.get(key)
            if type(value) in (int,float) and math.isfinite(value):setattr(result,key,max(lo,min(hi,float(value))))
        if data.get('learning_mode') in ('computer','paper','mixed'):result.learning_mode=data['learning_mode']
        # Only read active controls. Retired model choices and separate head calibrations are ignored.
        return result

    def as_dict(self):return dict(vars(self))

    @property
    def recommended_brow_threshold(self):
        if self.baseline is None:return None
        if self.frown_baseline is not None and self.frown_baseline-self.baseline>=max(.08,self.baseline_noise*3):
            return round(max(.10,min(.95,(self.baseline+self.frown_baseline)/2)),2)
        return round(max(.10,min(.95,self.baseline+.18)),2)


@dataclass(frozen=True)
class FeedbackEvent:
    kind: str
    text: str
    mood: str
    behavior_id: str | None = None


class ReminderGate:
    """Temporary user choices; monotonic deadlines do not change saved settings."""
    def __init__(self,clock=time.monotonic):
        self.clock=clock;self.snooze_until=0.;self.phone_until=0.;self.care_until=0.;self.head_until=0.;self.sigh_until=0.
        self.confused_until=0.;self.distracted_until=0.
        self._other_until={}

    @property
    def snoozed(self):return self.clock()<self.snooze_until
    @property
    def phone_paused(self):return self.clock()<self.phone_until
    @property
    def care_paused(self):return self.clock()<self.care_until
    @property
    def head_paused(self):return self.clock()<self.head_until

    @property
    def sigh_paused(self):return self.clock()<self.sigh_until
    @property
    def confused_paused(self):return self.clock()<self.confused_until
    @property
    def distracted_paused(self):return self.clock()<self.distracted_until

    def paused(self,kind):
        key='head' if kind=='head_down' else kind
        return (getattr(self,key+'_paused',False) or
                self.clock()<self._other_until.get(kind,-math.inf))

    def apply(self,response,kind):
        now=self.clock()
        if response=='research' and kind in {'phone','distracted'}:
            self.phone_until=max(self.phone_until,now+300)
            self.distracted_until=max(self.distracted_until,now+300)
        elif response=='thinking' and kind in {'care','confused','sigh'}:
            self.confused_until=max(self.confused_until,now+600)
            self.care_until=max(self.care_until,now+600)
            self.sigh_until=max(self.sigh_until,now+600)
        elif response=='paper' and kind=='head_down':self.head_until=max(self.head_until,now+600)
        elif response=='snooze':self.snooze_until=max(self.snooze_until,now+600)
        elif response=='false_positive':
            name={'phone':'phone_until','head_down':'head_until','sigh':'sigh_until','care':'care_until',
                  'confused':'confused_until','distracted':'distracted_until'}.get(kind)
            if name:setattr(self,name,max(getattr(self,name),now+60))
            else:self._other_until[kind]=max(self._other_until.get(kind,0.),now+60)

    def toggle_snooze(self):self.snooze_until=0. if self.snoozed else self.clock()+600

    def reset_round(self):
        self._other_until.clear()
        # 'Looking something up' belongs to the current learning round.
        self.phone_until=0.;self.care_until=0.;self.head_until=0.;self.sigh_until=0.
        self.confused_until=0.;self.distracted_until=0.


@dataclass
class _Evidence:
    duration: float = 0.
    last_seen: float | None = None
    active: bool = False

    def update(self, positive, now, dt):
        if positive:
            if self.active:self.duration+=dt
            elif self.last_seen is None or now-self.last_seen>1.:self.duration=0.
            self.last_seen=now
        elif self.last_seen is None or now-self.last_seen>1.:self.duration=0.
        self.active=positive


class ReminderPolicy:
    UNCERTAIN_RETENTION=1.25

    def __init__(self,settings=None):
        self.settings=settings or VisionSettings()
        self._last=None;self._phone=_Evidence();self._care=_Evidence()
        self._last_reminder=-math.inf
        self._last_by_kind={}
        self.last_kind=''
        self._uncertain_since=None;self._primary_id=None

    @property
    def phone_duration(self):return self._phone.duration

    @property
    def care_duration(self):return self._care.duration

    def reset_evidence(self):
        self._last=None;self._phone=_Evidence();self._care=_Evidence()
        self._uncertain_since=None

    def cooldown_remaining(self,now,kind=None):
        global_remaining=max(0.,min(30,self.settings.cooldown_seconds)-(now-self._last_reminder))
        if kind is None:return global_remaining
        return max(global_remaining,self.settings.cooldown_seconds-(now-self._last_by_kind.get(kind,-math.inf)))

    def update(self,observation,*,focus_active,pet_visible=True,snoozed=False,phone_paused=False,care_paused=False):
        now=observation.timestamp
        if not math.isfinite(now):self.reset_evidence();return None
        previous=self._last
        # No evidence may bridge paused capture, long inference gaps or clocks
        # from a previous camera session.
        max_gap=.75 if observation.asynchronous else 2.
        if previous is not None and (now<=previous or now-previous>max_gap):
            self.reset_evidence();previous=None
        dt=0. if previous is None else now-previous
        self._last=now
        s=self.settings
        if snoozed or not pet_visible or (s.focus_only and not focus_active):
            self.reset_evidence();self._last=now;return None
        if observation.primary_id is not None and observation.primary_id!=self._primary_id:
            self.reset_evidence();self._last=now;dt=0.
            self._primary_id=observation.primary_id
        if phone_paused:self._phone=_Evidence()
        if care_paused:self._care=_Evidence()
        if observation.user_state=='uncertain' and observation.face_fresh:
            if self._uncertain_since is None:self._uncertain_since=now
            # Freeze, never add this interval (or the first interval on return).
            self._phone.active=False;self._care.active=False
            if now-self._uncertain_since>self.UNCERTAIN_RETENTION:
                self._phone=_Evidence();self._care=_Evidence()
            return None
        if not observation.has_primary:
            self.reset_evidence();self._last=now;return None
        recovered = False
        if self._uncertain_since is not None:
            if now-self._uncertain_since>self.UNCERTAIN_RETENTION:
                self._phone=_Evidence();self._care=_Evidence()
            else:
                # Preserve only already measured evidence, not time spent in
                # uncertainty; keep the old dropout rule for other failures.
                recovered = True
                if self._care.duration:self._care.last_seen=now
            self._uncertain_since=None;dt=0.
        phone=s.phone_enabled and not phone_paused and observation.phone_in_use is True
        care=s.care_enabled and not care_paused and observation.brow_reliable and (
            observation.brow_active if observation.brow_active is not None else observation.brow_score>=s.brow_threshold)
        phone_time, phone_dt = observation.phone_tick(self._phone.last_seen) if phone else (now, dt)
        if recovered and self._phone.duration:
            self._phone.last_seen = phone_time
            phone_dt = 0.
        if phone_dt is not None:
            self._phone.update(phone,phone_time,phone_dt)
        self._care.update(care,now,dt)
        if self.cooldown_remaining(now)>0:return None
        event=None
        # Never act on a stale positive during a detection dropout.
        if care and self._care.duration>=s.care_seconds and self.cooldown_remaining(now,'care')<=0:
            event=FeedbackEvent('care','刚才似乎皱了会儿眉。\n需要我帮你拆解一下问题，还是休息一会？','care')
        elif phone and phone_dt is not None and self._phone.duration>=s.phone_seconds and self.cooldown_remaining(now,'phone')<=0:
            event=FeedbackEvent('phone','你好像看了一会儿手机。\n是在查资料，还是需要我提醒你继续？','remind')
        if event:
            self._last_reminder=now;self.last_kind=event.kind
            self._last_by_kind[event.kind]=now
            self._phone=_Evidence();self._care=_Evidence()
        return event


class BrowCalibration:
    """A short neutral-expression baseline, without storing any face images."""
    def __init__(self):
        self.samples=[];self.started=None;self.features=[];self.last=None;self.primary=None
        self.shoulder_ys=[];self.shoulder_widths=[];self.face_widths=[];self.body_timestamp=None

    def _clear(self):
        self.samples=[];self.features=[];self.started=None
        self.shoulder_ys=[];self.shoulder_widths=[];self.face_widths=[];self.body_timestamp=None

    def add(self,observation):
        if not observation.brow_reliable or not observation.face_fresh:
            self._clear()
            self.last=observation.timestamp;return None
        if self.last is not None and not 0<observation.timestamp-self.last<=.9:
            self._clear()
        if self.primary is not None and observation.primary_id is not None and self.primary!=observation.primary_id:
            self._clear()
        self.primary=observation.primary_id
        self.last=observation.timestamp
        if self.started is None:self.started=observation.timestamp
        self.samples.append(observation.brow_score)
        if observation.primary_features is not None:
            self.features.append(observation.primary_features)
            fw = observation.primary_features.box.x2 - observation.primary_features.box.x1
            if fw >= 0.02:
                self.face_widths.append(fw)
        if (len(observation.body_points) > 6
                and observation.body_points[5][2] >= 0.45 and observation.body_points[6][2] >= 0.45
                and observation.phone_timestamp != self.body_timestamp):
            self.shoulder_ys.append((observation.body_points[5][1] + observation.body_points[6][1]) / 2.0)
            sw = abs(observation.body_points[5][0] - observation.body_points[6][0])
            if sw >= 0.04:
                self.shoulder_widths.append(sw)
            self.body_timestamp = observation.phone_timestamp
        if observation.timestamp-self.started>=3. and len(self.samples)>=8:
            return float(statistics.median(self.samples))
        return None

    def median_feature(self,name):
        values=[getattr(f,name) for f in self.features if getattr(f,name,None) is not None]
        return float(statistics.median(values)) if values else None

    def median_shoulder_y(self):
        return float(statistics.median(self.shoulder_ys)) if len(self.shoulder_ys)>=2 else None

    def median_shoulder_width(self):
        return float(statistics.median(self.shoulder_widths)) if len(self.shoulder_widths)>=2 else None

    def median_face_width(self):
        return float(statistics.median(self.face_widths)) if len(self.face_widths)>=5 else None

    @property
    def noise(self):
        if not self.samples:return 0.
        median=statistics.median(self.samples)
        return float(statistics.median(abs(v-median) for v in self.samples))*1.4826

    @property
    def stable(self):
        for name in ('yaw','pitch'):
            values=[getattr(f,name) for f in self.features if getattr(f,name,None) is not None]
            if len(values)>2 and statistics.pstdev(values)>5.:return False
        return self.noise<=.12

"""Personal view calibration and media-free, reminder-independent intervals.

The signals describe observable actions. Missing faces never prove absence.
"""
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import math
from uuid import uuid4


class BrowSignal:
    """Smooth only the current reliable user's score; keep hidden time unknown."""
    def __init__(self,settings):self.settings=settings;self.reset()

    def reset(self):self.last=None;self.value=None;self.active=False;self.primary=None

    def apply(self,o):
        f=o.primary_features
        if f is None:
            # Legacy/offline observations keep their old explicit score.
            self.reset()
            return o
        now=o.timestamp;s=self.settings
        gap=self.last is None or not 0<now-self.last<=.75 or self.primary!=o.primary_id
        if gap:self.value=None;self.active=False
        dt=0. if gap else now-self.last
        self.last=now;self.primary=o.primary_id
        pose_ok=(f.yaw is not None and f.pitch is not None and abs(f.yaw)<=72 and abs(f.pitch)<=65)
        # Calibration supports a side camera, but does not legitimise a newly
        # occluded brow or a large turn away from the calibrated view.
        if s.neutral_yaw is not None and f.yaw is not None:
            pose_ok=pose_ok and abs(f.yaw-s.neutral_yaw)<=28
        if not o.frame_ok or not o.brow_reliable or not pose_ok:
            self.value=None;self.active=False
            return replace(o,brow_valid=False,brow_active=False)
        raw=f.brow_score
        if (s.baseline is not None and s.frown_baseline is not None
            and s.neutral_geometry is not None and s.frown_geometry is not None
            and f.brow_geometry is not None):
            span=s.neutral_geometry-s.frown_geometry
            # Geometry is a supporting cue only if the two calibration states
            # really separate. Fusing correlated cues is not a probability.
            if span>.015 and s.frown_baseline-s.baseline>=.08:
                level=max(0.,min(1.,(s.neutral_geometry-f.brow_geometry)/span))
                geometric=s.baseline+level*(s.frown_baseline-s.baseline)
                raw=.75*raw+.25*geometric
        alpha=1. if self.value is None else 1-math.exp(-dt/.35)
        self.value=raw if self.value is None else self.value+alpha*(raw-self.value)
        threshold=s.brow_threshold
        self.active=self.value>=threshold if not self.active else self.value>=max(.02,threshold-.04)
        return replace(o,brow_score=self.value,brow_active=self.active)


def head_down(o,settings):
    f=o.primary_features
    if (not o.frame_ok or not o.has_primary or f is None or not f.quality_ok or f.pitch is None
        or settings.neutral_pitch is None):return None
    if f.yaw is None or abs(f.yaw)>72:return None
    if settings.neutral_yaw is not None and abs(f.yaw-settings.neutral_yaw)>28:return None
    return f.pitch-settings.neutral_pitch>=18.


class BehaviorTracker:
    """Interval events independent of bubbles, cool-downs and reminder snooze.

    Duration integrates adjacent valid observations, not wall time through an
    occlusion. Call flush/reset at a study-round boundary before changing IDs.
    """
    def __init__(self,settings):self.settings=settings;self.reset()

    def reset(self):
        self.last=None;self.segments={};self.state='unknown';self.reason='未观测'
        self.no_person_since=None;self.person_anchor=None;self.primary=None
        self.wall_anchor=None;self.mono_anchor=None;self._output=[]
        self.person_anchor_seen=None;self.away_confirmed=False;self.unknown_since=None

    def wall(self,t):
        if self.wall_anchor is None:
            self.wall_anchor=datetime.now(timezone.utc);self.mono_anchor=t
        return (self.wall_anchor+timedelta(seconds=t-self.mono_anchor)).isoformat(timespec='microseconds')

    def _emit(self,segment,closed=False):
        if not segment['confirmed']:return
        self._output.append({'id':segment['id'],'type':segment['type'],
            'started_at':self.wall(segment['start']),'ended_at':self.wall(segment['end']),
            'duration':round(segment['duration'],4),'status':'closed' if closed else 'ongoing',
            'evidence':dict(segment['evidence'])})
        segment['emitted']=segment['end']

    def _close(self,kind):
        segment=self.segments.pop(kind,None)
        if segment:self._emit(segment,True)

    def _track(self,kind,positive,now,dt,threshold=0.,evidence=None):
        segment=self.segments.get(kind)
        if positive is None:
            if segment:
                segment['active']=False
                if now-segment['last_positive']>.8:self._close(kind)
            return
        if positive:
            if segment is not None and not segment['active'] and now-segment['last_positive']>.8:
                self._close(kind);segment=None
            if segment is None:
                segment={'id':uuid4().hex,'type':kind,'start':now,'end':now,'duration':0.,
                    'last_positive':now,'active':True,'confirmed':False,'emitted':-math.inf,
                    'evidence':evidence or {}}
                self.segments[kind]=segment
            elif segment['active']:segment['duration']+=dt
            segment['end']=now;segment['last_positive']=now;segment['active']=True
            segment['confirmed']=segment['duration']>=threshold
            if segment['confirmed'] and now-segment['emitted']>=1.:self._emit(segment)
        elif segment:
            segment['active']=False
            if now-segment['last_positive']>=.8:self._close(kind)

    def _presence(self,o):
        if not o.frame_ok or not o.face_fresh:
            self.no_person_since=None;return 'unknown','画面质量不足或结果过期'
        if o.person_state is not None:
            if o.primary_body is not None:
                self.person_anchor = o.primary_body
                self.person_anchor_seen = o.timestamp
                self.no_person_since = None
                self.away_confirmed = False
                return 'present', '已跟踪到主用户人体'
            if not o.person_fresh or o.person_state != 'missing':
                self.no_person_since = None
                return 'unknown', '等待确认主用户人体'
            if self.person_anchor is not None and any(
                    self.person_anchor.contains((f.x1+f.x2)/2, (f.y1+f.y2)/2) for f in o.faces):
                self.no_person_since = None
                return 'unknown', '原工位仍有人脸，等待确认人体'
        elif o.user_state=='multiple':
            self.no_person_since=None;self.person_anchor=None;self.person_anchor_seen=None;self.away_confirmed=False
            return 'unknown','多人入镜，无法归属主用户'
        elif o.person_fresh and len(o.persons)>1:
            self.no_person_since=None;self.person_anchor=None;self.person_anchor_seen=None;self.away_confirmed=False
            return 'unknown','多个人体候选，暂停工位关联'
        elif o.has_primary:
            face=o.faces[o.primary_face if o.primary_face is not None else 0]
            candidates=[p for p in o.persons if p.contains((face.x1+face.x2)/2,(face.y1+face.y2)/2)]
            if o.person_fresh and len(candidates)==1:
                self.person_anchor=candidates[0];self.person_anchor_seen=o.timestamp
            self.away_confirmed=False;self.no_person_since=None;return 'present','可靠主用户在画面内'
        elif o.person_fresh and o.persons:
            self.no_person_since=None;self.away_confirmed=False
            if self.person_anchor_seen is None or o.timestamp-self.person_anchor_seen>6.:
                self.person_anchor=None;self.person_anchor_seen=None
            if len(o.persons)==1 and self.person_anchor is not None:
                p=o.persons[0];a=self.person_anchor
                if abs((p.x1+p.x2-a.x1-a.x2)/2)<.22 and abs((p.y1+p.y2-a.y1-a.y2)/2)<.25:
                    return 'present','面部不可见，原工位人体仍可关联'
            return 'unknown','检测到人体但无法确认是原工位用户'
        empty = o.person_state == 'missing' or (not o.persons and not o.faces)
        if o.person_fresh and empty and (self.person_anchor is not None or self.away_confirmed):
            if self.away_confirmed:return 'away','持续确认原工位无人'
            if self.no_person_since is None:self.no_person_since=o.timestamp
            if o.timestamp-self.no_person_since>=self.settings.presence_seconds:
                self.away_confirmed=True;self.person_anchor=None;self.person_anchor_seen=None
                return 'away','持续未检测到原工位的主用户'
            return 'unknown','正在确认是否离位'
        self.no_person_since=None
        return 'unknown','面部暂不可见，不能直接判断离位'

    def update(self,o,*,active=True):
        self._output=[];now=o.timestamp
        if not math.isfinite(now):return []
        if not active:
            result=self.flush()
            if self.last is not None and now-self.last>.9:
                self.person_anchor=None;self.person_anchor_seen=None;self.away_confirmed=False
                self.no_person_since=None
            if self.primary is not None and o.primary_id is not None and self.primary!=o.primary_id:
                self.person_anchor=None;self.person_anchor_seen=None;self.away_confirmed=False
                self.no_person_since=None
            self.last=now
            if o.primary_id is not None:self.primary=o.primary_id
            self.state,self.reason=self._presence(o)
            return result
        if self.last is not None and now<=self.last:return []
        gap=self.last is not None and now-self.last>.9
        dt=now-self.last if self.last is not None and not gap else 0.
        if gap:
            for kind in list(self.segments):self._close(kind)
            self.no_person_since=None;self.person_anchor=None;self.person_anchor_seen=None;self.away_confirmed=False
        if self.primary is not None and o.primary_id is not None and self.primary!=o.primary_id:
            for kind in list(self.segments):self._close(kind)
            self.person_anchor=None;self.person_anchor_seen=None;self.away_confirmed=False;self.no_person_since=None;dt=0.
        if o.primary_id is not None:self.primary=o.primary_id
        self.wall(now);self.last=now
        state,reason=self._presence(o);self.state=state;self.reason=reason
        if state=='unknown':
            if self.unknown_since is None:self.unknown_since=now
            if now-self.unknown_since>6. and self.no_person_since is None:
                self.person_anchor=None;self.person_anchor_seen=None;self.away_confirmed=False
        else:self.unknown_since=None
        presence_type={'present':'presence','away':'away','unknown':'unknown'}[state]
        for kind in ('presence','away','unknown'):
            previous = self.segments.get(kind)
            if kind != presence_type and previous is not None:
                # Consecutive observations share a transition boundary. A gap
                # or primary-user change has already closed the old interval.
                previous['end'] = now
                previous['duration'] += dt
                self._close(kind)
        self._track(presence_type,True,now,dt if presence_type in self.segments else 0.,evidence={'reason':reason})
        phone=o.phone_in_use
        care=(o.brow_active if o.brow_active is not None else o.brow_score>=self.settings.brow_threshold) if o.brow_reliable else None
        last_phone = self.segments.get('phone', {}).get('last_positive')
        phone_time, phone_dt = o.phone_tick(last_phone) if phone else (now, dt)
        if phone_dt is not None:
            self._track('phone',phone,phone_time,phone_dt,self.settings.phone_seconds,
                        {'basis':'视线持续指向手机，用途未确认'})
        self._track('care',care,now,dt,self.settings.care_seconds,{'basis':'持续眉部动作，不推断情绪'})
        self._track('head_down',head_down(o,self.settings),now,dt,self.settings.head_seconds,
            {'basis':'相对于已校准学习姿态的持续低头','mode':self.settings.learning_mode})
        return list(self._output)

    def event_id(self,kind):
        segment=self.segments.get(kind)
        return segment['id'] if segment and segment['confirmed'] else None

    def active_episode(self, kind, now):
        """A historical segment can remain open briefly after a signal is lost."""
        segment = self.segments.get(kind)
        if segment and segment['active'] and 0 <= now - segment['last_positive'] <= 2:
            return self.event_id(kind)
        return None

    def flush(self):
        self._output=[]
        for kind in list(self.segments):self._close(kind)
        return list(self._output)


@dataclass(frozen=True)
class VisualCueSnapshot:
    """Sliding-window summary of fine-grained visual cues for state fusion."""
    timestamp: float = 0.0
    valid_face: bool = False
    expression_score: float = 0.0
    expression_seconds: float = 0.0
    expression_bursts_120s: int = 0
    hand_face_seconds: float = 0.0
    head_tilt_seconds: float = 0.0
    head_turn_seconds: float = 0.0
    yaw_switches_30s: int = 0
    gaze_away_seconds: float = 0.0
    eyes_closed_seconds: float = 0.0
    perclos_30s: float = 0.0
    yawn_seconds: float = 0.0
    yawn_count_120s: int = 0
    slouch_seconds: float = 0.0
    too_close_seconds: float = 0.0
    smile_score: float = 0.0
    smile_seconds: float = 0.0


class VisualCueTracker:
    """Extract temporal visual sub-cues without storing images or raw landmarks."""
    MAX_GAP = 0.9

    def __init__(self, settings):
        self.settings = settings
        self.reset()

    def reset(self):
        self._last = None
        self._primary = None
        self._smile_seconds = 0.
        self._expr_smooth = None
        self._expr_seconds = 0.0
        self._expr_in_burst = False
        self._expr_bursts: deque[float] = deque(maxlen=32)
        self._hand_face_seconds = 0.0
        self._hand_face_grace = 0.0
        self._head_tilt_seconds = 0.0
        self._head_turn_seconds = 0.0
        self._gaze_away_seconds = 0.0
        self._eyes_closed_seconds = 0.0
        self._blink_window: deque[tuple[float, float, bool]] = deque(maxlen=600)
        self._yawn_seconds = 0.0
        self._yawn_counted = False
        self._yawns: deque[float] = deque(maxlen=16)
        self._yaw_anchor: float | None = None
        self._yaw_dir: int = 0
        self._yaw_switches: deque[float] = deque(maxlen=48)
        self._sigh_motion: deque[tuple[float,float,float,float|None]] = deque(maxlen=45)
        self._slouch_seconds = 0.0
        self._too_close_seconds = 0.0
        self.latest = VisualCueSnapshot()

    def _clear_continuous(self):
        self._smile_seconds = 0.
        self._expr_smooth = None
        self._expr_seconds = 0.0
        self._expr_in_burst = False
        self._hand_face_seconds = 0.0
        self._hand_face_grace = 0.0
        self._head_tilt_seconds = 0.0
        self._head_turn_seconds = 0.0
        self._gaze_away_seconds = 0.0
        self._eyes_closed_seconds = 0.0
        self._yawn_seconds = 0.0
        self._yawn_counted = False
        self._yaw_anchor = None
        self._yaw_dir = 0
        self._sigh_motion.clear()
        self._slouch_seconds = 0.0
        self._too_close_seconds = 0.0

    def sigh_visual_check(self,timestamp):
        """Reject continuous mouth motion or corroborate a brief breath/shoulder drop."""
        recent=[row for row in self._sigh_motion if 0<=timestamp-row[0]<=1.8]
        if not recent or timestamp-recent[-1][0]>.6:return 'neutral'
        jaws=[row[1] for row in recent if timestamp-row[0]<=1.5]
        transitions=0;last=None
        for jaw in jaws:
            state=1 if jaw>=.20 else 0 if jaw<=.08 else None
            if state is not None:
                if last is not None and state!=last:transitions+=1
                last=state
        if transitions>=3 and max(jaws,default=0)-min(jaws,default=0)>=.12:return 'speaking'
        mouth=[max(row[1],row[2]) for row in recent]
        if any(.08<=value<=.45 for value in mouth):return 'corroborated'
        shoulders=[row[3] for row in recent if row[3] is not None]
        if len(shoulders)>=3:
            low=min(range(len(shoulders)),key=shoulders.__getitem__)
            if low<len(shoulders)-1 and max(shoulders[low+1:])-shoulders[low]>=.008:
                return 'corroborated'
        return 'neutral'

    def update(self, o) -> VisualCueSnapshot:
        now = o.timestamp
        if not math.isfinite(now):
            self.reset()
            return self.latest
        if self._last is not None and now <= self._last:
            return self.latest
        gap = self._last is None or (now - self._last > self.MAX_GAP)
        user_changed = (self._primary is not None and o.primary_id is not None
                        and o.primary_id != self._primary)
        dt = 0.0 if (gap or user_changed) else (now - self._last)
        self._last = now
        if user_changed:
            self.reset()
            self._last = now
        elif gap:
            self._clear_continuous()
        if o.primary_id is not None:
            self._primary = o.primary_id

        # Prune sliding-window event histories regardless of momentary occlusion.
        while self._expr_bursts and now - self._expr_bursts[0] > 120.0:
            self._expr_bursts.popleft()
        while self._yawns and now - self._yawns[0] > 120.0:
            self._yawns.popleft()
        while self._yaw_switches and now - self._yaw_switches[0] > 30.0:
            self._yaw_switches.popleft()
        while self._blink_window and now - self._blink_window[0][0] > 30.0:
            self._blink_window.popleft()

        s = self.settings
        f = o.primary_features
        shoulder_y = None
        shoulder_w = None
        if len(o.body_points) > 6 and o.body_points[5][2] >= 0.45 and o.body_points[6][2] >= 0.45:
            shoulder_y = (o.body_points[5][1] + o.body_points[6][1]) / 2.0
            shoulder_w = abs(o.body_points[5][0] - o.body_points[6][0])

        def _update_slouch(face_hidden=False):
            if shoulder_y is None or s.neutral_shoulder_y is None:
                self._slouch_seconds = max(0.0, self._slouch_seconds - dt * 1.5)
                return
            ref_w = max(0.06, s.neutral_shoulder_width or shoulder_w or 0.20)
            drop = shoulder_y - s.neutral_shoulder_y
            drop_ratio = drop / ref_w
            min_ratio = 0.28 if face_hidden else 0.24
            if drop >= 0.065 and drop_ratio >= min_ratio:
                self._slouch_seconds += dt
            else:
                self._slouch_seconds = max(0.0, self._slouch_seconds - dt * 2.0)

        if not o.frame_ok or not o.has_primary or f is None:
            prev_slouch = self._slouch_seconds
            self._clear_continuous()
            # Keep accumulating slouch/desk-nap when the student lowers their head onto the desk
            # so the face disappears while single-person shoulders remain clearly dropped.
            associated = o.primary_body is not None if o.person_state is not None else len(o.persons) == 1
            if o.frame_ok and o.person_fresh and associated and shoulder_y is not None and s.neutral_shoulder_y is not None:
                self._slouch_seconds = prev_slouch
                _update_slouch(face_hidden=True)
            self.latest = VisualCueSnapshot(
                timestamp=now,
                valid_face=False,
                expression_bursts_120s=len(self._expr_bursts),
                yaw_switches_30s=len(self._yaw_switches),
                perclos_30s=self._compute_perclos(),
                yawn_count_120s=len(self._yawns),
                slouch_seconds=round(self._slouch_seconds, 2),
                too_close_seconds=round(self._too_close_seconds, 2),
            )
            return self.latest

        funnel=dict(f.blendshapes).get('mouthFunnel',0.)
        shoulder=shoulder_y if (len(o.body_points)>6 and o.body_points[5][2]>=.5 and o.body_points[6][2]>=.5) else None
        self._sigh_motion.append((now,f.jaw_open,max(0.,min(1.,funnel)),shoulder))
        while self._sigh_motion and now-self._sigh_motion[0][0]>2.0:self._sigh_motion.popleft()

        # 0. Body posture cues: desk slouching / leaning too close to screen.
        _update_slouch(face_hidden=False)
        face_w = f.box.x2 - f.box.x1
        too_close = False
        if s.neutral_face_width is not None and s.neutral_face_width >= 0.04 and face_w > 0.0:
            face_ratio = face_w / s.neutral_face_width
            yaw_aligned = (s.neutral_yaw is None or f.yaw is None or abs(f.yaw - s.neutral_yaw) <= 22.0)
            if shoulder_w is not None and s.neutral_shoulder_width is not None and s.neutral_shoulder_width >= 0.05:
                shoulder_ratio = shoulder_w / s.neutral_shoulder_width
                too_close = face_ratio >= 1.30 and shoulder_ratio >= 1.15
            else:
                too_close = yaw_aligned and face_ratio >= 1.35
        if too_close:
            self._too_close_seconds += dt
        else:
            self._too_close_seconds = max(0.0, self._too_close_seconds - dt * 2.0)

        # 1. Head turn (relative to calibrated neutral_yaw) & calibration-free yaw oscillation.
        if f.yaw is not None and math.isfinite(f.yaw):
            if s.neutral_yaw is not None and abs(f.yaw - s.neutral_yaw) >= 25.0:
                self._head_turn_seconds += dt
            else:
                self._head_turn_seconds = max(0.0, self._head_turn_seconds - dt * 2.0)

            if self._yaw_anchor is None:
                self._yaw_anchor = f.yaw
            else:
                delta_yaw = f.yaw - self._yaw_anchor
                if abs(delta_yaw) >= 22.0:
                    direction = 1 if delta_yaw > 0 else -1
                    if self._yaw_dir != 0 and direction != self._yaw_dir:
                        self._yaw_switches.append(now)
                    self._yaw_dir = direction
                    self._yaw_anchor = f.yaw
                elif (self._yaw_dir > 0 and f.yaw > self._yaw_anchor) or (self._yaw_dir < 0 and f.yaw < self._yaw_anchor):
                    self._yaw_anchor = f.yaw

        # 2. Head roll tilt relative to calibrated neutral_roll.
        if f.roll is not None and s.neutral_roll is not None and abs(f.roll - s.neutral_roll) >= 12.0:
            self._head_tilt_seconds += dt
        else:
            self._head_tilt_seconds = max(0.0, self._head_tilt_seconds - dt * 2.0)

        # 3. Hand near face (chin-rest / head-scratch without phone).
        if o.hand_near_face:
            self._hand_face_seconds += dt
            self._hand_face_grace = 0.0
        else:
            self._hand_face_grace += dt
            if self._hand_face_grace >= 0.8:
                self._hand_face_seconds = 0.0

        # Quality-gated fine facial blendshape cues.
        pose_near_neutral = (
            f.quality_ok
            and f.yaw is not None and f.pitch is not None
            and abs(f.yaw) <= 72.0 and abs(f.pitch) <= 65.0
            and (s.neutral_yaw is None or abs(f.yaw - s.neutral_yaw) <= 28.0)
        )
        smile = f.smile_score if pose_near_neutral else 0.
        self._smile_seconds = self._smile_seconds + dt if smile >= .45 else 0.
        if pose_near_neutral:
            raw_expr = f.confusion_expression
            alpha = 1.0 if self._expr_smooth is None else 1.0 - math.exp(-max(0.0, dt) / 0.35)
            self._expr_smooth = raw_expr if self._expr_smooth is None else self._expr_smooth + alpha * (raw_expr - self._expr_smooth)
            base = s.baseline if s.baseline is not None else 0.12
            expr_threshold = max(0.26, min(0.75, 0.55 * s.brow_threshold + 0.35 * base + 0.08))
            if self._expr_smooth >= expr_threshold:
                self._expr_seconds += dt
                if self._expr_seconds >= 1.2 and not self._expr_in_burst:
                    self._expr_in_burst = True
                    self._expr_bursts.append(now)
            else:
                self._expr_seconds = max(0.0, self._expr_seconds - dt * 1.5)
                if self._expr_smooth < expr_threshold - 0.05:
                    self._expr_in_burst = False

            # Off-center eye gaze only when head is facing near the calibrated working view.
            head_centered = (abs(f.yaw - s.neutral_yaw) <= 18.0) if s.neutral_yaw is not None else (abs(f.yaw) <= 20.0)
            if head_centered and f.gaze_off_center >= 0.55:
                self._gaze_away_seconds += dt
            else:
                self._gaze_away_seconds = max(0.0, self._gaze_away_seconds - dt * 2.0)

            # Drowsiness: exclude downward reading gaze where eyelids naturally lower.
            looking_down = bool(head_down(o, s)) or f.eyes_down >= 0.62
            closed = (not looking_down) and (f.eye_blink >= 0.58)
            if dt > 0 and not looking_down:
                self._blink_window.append((now, dt, closed))
            if closed:
                self._eyes_closed_seconds += dt
            else:
                self._eyes_closed_seconds = 0.0

            # Yawning: sustained wide jaw opening (distinct from brief speech).
            if f.jaw_open >= 0.52:
                self._yawn_seconds += dt
                if 1.4 <= self._yawn_seconds <= 6.0 and not self._yawn_counted:
                    self._yawn_counted = True
                    self._yawns.append(now)
            else:
                self._yawn_seconds = 0.0
                self._yawn_counted = False
        else:
            self._expr_smooth = None
            self._expr_seconds = 0.0
            self._expr_in_burst = False
            self._gaze_away_seconds = 0.0
            self._eyes_closed_seconds = 0.0
            self._yawn_seconds = 0.0
            self._yawn_counted = False

        self.latest = VisualCueSnapshot(
            timestamp=now,
            valid_face=pose_near_neutral,
            smile_score=round(smile, 3), smile_seconds=round(self._smile_seconds, 2),
            expression_score=round(self._expr_smooth or 0.0, 3),
            expression_seconds=round(self._expr_seconds, 2),
            expression_bursts_120s=len(self._expr_bursts),
            hand_face_seconds=round(self._hand_face_seconds, 2),
            head_tilt_seconds=round(self._head_tilt_seconds, 2),
            head_turn_seconds=round(self._head_turn_seconds, 2),
            yaw_switches_30s=len(self._yaw_switches),
            gaze_away_seconds=round(self._gaze_away_seconds, 2),
            eyes_closed_seconds=round(self._eyes_closed_seconds, 2),
            perclos_30s=self._compute_perclos(),
            yawn_seconds=round(self._yawn_seconds, 2),
            yawn_count_120s=len(self._yawns),
            slouch_seconds=round(self._slouch_seconds, 2),
            too_close_seconds=round(self._too_close_seconds, 2),
        )
        return self.latest

    def _compute_perclos(self) -> float:
        total = sum(dt for _, dt, _ in self._blink_window)
        if total < 8.0:
            return 0.0
        closed = sum(dt for _, dt, is_closed in self._blink_window if is_closed)
        return round(min(1.0, closed / total), 3)


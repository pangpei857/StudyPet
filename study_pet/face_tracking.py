"""Conservative geometry tracking; no identity recognition or image retention."""
from dataclasses import dataclass,field,replace
import logging
import math

from .perception import Box,Observation

log=logging.getLogger(__name__)
# Keep these compact state-change diagnostics in the existing application log.
log.setLevel(logging.INFO)


def area(box):return max(0.,box.x2-box.x1)*max(0.,box.y2-box.y1)


def center(box):return ((box.x1+box.x2)/2,(box.y1+box.y2)/2)


def overlap(a,b):
    return max(0.,min(a.x2,b.x2)-max(a.x1,b.x1))*max(0.,min(a.y2,b.y2)-max(a.y1,b.y1))


def valid(box):
    return all(math.isfinite(v) for v in (box.x1,box.y1,box.x2,box.y2)) and area(box)>0


def match_score(previous,current):
    if not valid(previous) or not valid(current) or not .5<=area(current)/area(previous)<=2.:return -1.
    intersection=overlap(previous,current)
    iou=intersection/(area(previous)+area(current)-intersection)
    distance=math.dist(center(previous),center(current))
    diagonal=math.hypot(previous.x2-previous.x1,previous.y2-previous.y1)
    if iou<.25 or distance>diagonal*.5:return -1.
    return iou-distance/max(diagonal,.001)*.2


@dataclass
class _Extra:
    box: Box
    last_seen: float
    samples: list = field(default_factory=list)
    away_since: float | None = None
    established_away: bool = False
    attached: bool = False
    last_aligned: float | None = None


class FaceDiagnostics:
    """Called in the GUI process, whose logging handler owns momo.log."""
    def __init__(self):self._last=-math.inf;self._key=None

    def record(self,o):
        if o.face_state is None or not math.isfinite(o.timestamp):return
        key=(o.face_state,o.face_reason,o.person_state,len(o.filtered_faces))
        if key==self._key or o.timestamp-self._last<1.:return
        skew=None if o.phone_timestamp is None or not math.isfinite(o.phone_timestamp) else round((o.timestamp-o.phone_timestamp)*1000)
        log.info('face_state=%s reason=%s person_state=%s candidates=%d filtered=%d primary=%s phone_skew_ms=%s',
            o.face_state,o.face_reason,o.person_state,len(o.faces),len(o.filtered_faces),o.primary_id,skew)
        self._last=o.timestamp;self._key=key


class PrimaryFaceTracker:
    ACQUIRE_SECONDS=.35
    BODY_ACQUIRE_SECONDS=.20
    TRACK_TTL=.75
    PHONE_SKEW=.35

    def __init__(self):
        self._next_id=0
        self.reset()

    def reset(self):
        self._box=None;self._seen=None;self._started=None;self._matches=0
        self._id=None;self._last=None;self._extras=[];self._phone_time=None

    def _finish(self,o,state,reason,index=None,filtered=()):
        feature=(o.face_features[index] if state=='single' and index is not None
            and index<len(o.face_features) and o.face_features[index].box==o.faces[index] else None)
        result=replace(o,face_state=state,face_reason=reason,primary_face=index,
            primary_id=self._id,filtered_faces=tuple(filtered),
            brow_score=feature.brow_score if feature is not None else 0.,
            eyes_down=feature.eyes_down if feature is not None else 0.,
            brow_valid=feature is not None and feature.brow_valid)
        return result

    def _phone_aligned(self,o):
        stamp=o.phone_timestamp
        if not o.phone_fresh or stamp is None or not math.isfinite(stamp):return False
        if self._phone_time is not None and stamp<self._phone_time:return False
        self._phone_time=stamp
        # A result from a future capture cannot explain this face frame.
        return 0<=o.timestamp-stamp<=self.PHONE_SKEW

    @staticmethod
    def _inside_phone(face,phones):
        return [p for p in phones if valid(p) and p.score>=.45 and
            overlap(face,p)/area(face)>=.85 and p.contains(*center(face))]

    def _attached(self,track,face,o,aligned):
        now=o.timestamp
        if not o.phone_fresh or (aligned and not o.phones):
            track.attached=False;track.samples.clear()
        if not aligned:return False
        candidates=self._inside_phone(face,o.phones)
        small=(area(face)<=area(self._box)*.20 and
            face.x2-face.x1<=(self._box.x2-self._box.x1)*.5 and
            face.y2-face.y1<=(self._box.y2-self._box.y1)*.6)
        if not candidates or not small:
            if o.phones:
                if track.away_since is None:track.away_since=now
                if now-track.away_since>=.35:track.established_away=True
            track.attached=False;track.samples.clear()
            return False
        track.away_since=None
        if track.established_away:return False
        phone=max(candidates,key=lambda p:overlap(face,p))
        px,py=center(phone);fx,fy=center(face)
        relative=((fx-phone.x1)/(phone.x2-phone.x1),(fy-phone.y1)/(phone.y2-phone.y1))
        sample=(o.phone_timestamp,px,py,fx,fy,relative)
        if track.last_aligned is not None and now-track.last_aligned>.6:
            track.attached=False;track.samples.clear()
        track.last_aligned=now
        if track.samples and math.dist(relative,track.samples[-1][5])>.12:
            track.attached=False;track.samples.clear()
        if not track.samples or o.phone_timestamp>track.samples[-1][0]:track.samples.append(sample)
        track.samples[:]=track.samples[-8:]
        if track.attached:return True
        # Containment alone is ambiguous. Require three independent phone
        # captures plus measurable co-motion of the phone and extra face.
        for first in track.samples[:-2]:
            delta_phone=(px-first[1],py-first[2]);delta_face=(fx-first[3],fy-first[4])
            if (o.phone_timestamp-first[0]>=.5 and math.hypot(*delta_phone)>=.02
                and math.dist(delta_phone,delta_face)<=.015
                and math.dist(relative,first[5])<=.12):
                track.attached=True;return True
        return False

    def update(self, o: Observation):
        now = o.timestamp
        if not math.isfinite(now) or (self._last is not None and now <= self._last):
            return self._finish(o, 'uncertain', 'invalid_timestamp')
        self._last = now
        body_tracking = o.person_state is not None
        if body_tracking:
            if o.primary_id != self._id:
                self._box = None
                self._seen = None
                self._started = None
                self._matches = 0
                self._extras = []
            self._id = o.primary_id
        if not o.face_fresh or not o.frame_ok:
            return self._finish(o, 'uncertain', 'stale_face')
        if body_tracking and o.primary_body is None:
            return self._finish(o, 'uncertain', 'primary_missing' if self._id is not None else 'acquiring_primary')

        aligned = self._phone_aligned(o)
        tracks = [t for t in self._extras if now - t.last_seen <= .5]
        recent = self._seen is not None and now - self._seen <= self.TRACK_TTL
        matched_candidates = []
        fallback_candidates = []
        for i, box in enumerate(o.faces):
            if not valid(box):
                continue
            if aligned and self._inside_phone(box, o.phones):
                continue
            score = match_score(self._box, box) if recent else -1.
            if body_tracking:
                x, y = center(box)
                person = o.primary_body
                if not person.contains(x, y, .04) or y > person.y1 + .80 * (person.y2 - person.y1):
                    continue
                # A passer-by walking behind the foreground primary user must not
                # invalidate the primary user's own face.
                belongs_to_peer = False
                for j, p in enumerate(o.persons):
                    if j == o.primary_person or not p.contains(x, y):
                        continue
                    if score >= 0:
                        continue
                    peer_behind = area(p) < .75 * area(person) or p.y2 < person.y2 - .08
                    if peer_behind:
                        if not person.contains(x, y) or area(box) < .025 * area(person):
                            belongs_to_peer = True
                            break
                    else:
                        belongs_to_peer = True
                        break
                if belongs_to_peer:
                    continue
            if recent and score >= 0:
                if any(match_score(t.box, box) >= max(0., score - .12) for t in tracks):
                    continue
                matched_candidates.append((score, i))
            elif body_tracking or (not recent and self._box is None):
                if area(box) < .005 or not .40 <= (box.x2 - box.x1) / (box.y2 - box.y1) <= 1.9:
                    continue
                if any(match_score(t.box, box) >= 0. for t in tracks):
                    continue
                fallback_candidates.append((area(box), i))

        index = None
        if matched_candidates:
            matched_candidates.sort(reverse=True)
            if len(matched_candidates) == 1 or matched_candidates[0][0] - matched_candidates[1][0] > .15:
                index = matched_candidates[0][1]
        elif fallback_candidates:
            fallback_candidates.sort(reverse=True)
            if len(fallback_candidates) == 1 or fallback_candidates[0][0] >= fallback_candidates[1][0] * 1.8:
                index = fallback_candidates[0][1]

        if index is not None:
            if self._id is None:
                self._next_id += 1
                self._id = self._next_id
            if not recent:
                self._started = now
                self._matches = 0
            self._box = o.faces[index]
            self._seen = now
            self._matches += 1
        min_matches = 2 if body_tracking else 3
        min_seconds = self.BODY_ACQUIRE_SECONDS if body_tracking else self.ACQUIRE_SECONDS
        stable = (index is not None and self._matches >= min_matches
                  and self._started is not None and now - self._started >= min_seconds)

        # Label phone-case faces separately from genuine secondary users. Only
        # remember new extras when the primary assignment itself is reliable.
        new_tracks = []
        filtered = []
        for i, box in enumerate(o.faces):
            if i == index or not valid(box):
                continue
            ranked = sorted(((match_score(t.box, box), j) for j, t in enumerate(tracks)), reverse=True)
            if ranked and ranked[0][0] >= 0:
                track = tracks.pop(ranked[0][1])
            elif index is not None:
                track = _Extra(box, now)
            else:
                continue
            track.box = box
            track.last_seen = now
            new_tracks.append(track)
            if index is not None and self._attached(track, box, o, aligned) and stable:
                filtered.append(i)
        self._extras = new_tracks + tracks
        if not stable:
            reason = 'acquiring_primary' if index is not None or self._id is None else 'primary_missing'
            return self._finish(o, 'uncertain', reason, index)
        reason = 'phone_attached_filtered' if filtered else 'stable_primary'
        if not body_tracking and any(i != index and i not in filtered and valid(b)
                                     for i, b in enumerate(o.faces)):
            # A face-only source has no way to assign hands to different people.
            o = replace(o, hands=(), body_points=())
        return self._finish(o, 'single', reason, index, filtered)

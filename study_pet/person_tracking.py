"""Camera-session tracking using body boxes and temporary torso colour samples."""
from dataclasses import replace
import math

import numpy as np

from .face_tracking import area, center, overlap, valid


def _bgr_to_luma_chroma(bgr):
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    return np.stack((luma, b - luma, r - luma), axis=-1)


def _torso_colours(frame, box):
    height, width = frame.shape[:2]
    span_x, span_y = box.x2 - box.x1, box.y2 - box.y1
    left = max(0, int(width * (box.x1 + .25 * span_x)))
    right = min(width, int(width * (box.x1 + .75 * span_x)))
    samples = []
    # Cover mid-chest and lower-chest/shoulders so close-up desk webcams
    # sample clothing rather than only face/neck skin.
    for start, end in ((.40, .62), (.62, .84)):
        top = max(0, int(height * (box.y1 + start * span_y)))
        bottom = min(height, int(height * (box.y1 + end * span_y)))
        patch = frame[top:bottom:3, left:right:3]
        if patch.size < 12:
            continue
        samples.append(np.median(patch, axis=(0, 1)).astype(np.float32))
    if not samples:
        return None
    if len(samples) == 1:
        samples.append(samples[0].copy())
    return np.asarray(samples, dtype=np.float32)


def torso_difference(frame, box, reference):
    colours = _torso_colours(frame, box)
    if colours is None or reference is None:
        return math.inf
    cur = _bgr_to_luma_chroma(colours)
    ref = _bgr_to_luma_chroma(np.asarray(reference, dtype=np.float32))
    delta = np.abs(cur - ref)
    # Dampen pure brightness shifts (auto-exposure / screen glow) while keeping
    # strong sensitivity to genuinely different clothing colours.
    band_diffs = 0.45 * delta[:, 0] + 0.65 * delta[:, 1] + 0.65 * delta[:, 2]
    # Weight the best-matching band more heavily so raising a hand, cup or
    # phone in front of one half of the chest does not break lock.
    return float(0.65 * np.min(band_diffs) + 0.35 * np.mean(band_diffs))


def _body_match_score(previous, current):
    if not valid(previous) or not valid(current):
        return -1.
    ratio = area(current) / area(previous)
    if not .35 <= ratio <= 2.8:
        return -1.
    intersection = overlap(previous, current)
    iou = intersection / (area(previous) + area(current) - intersection)
    distance = math.dist(center(previous), center(current))
    diagonal = math.hypot(previous.x2 - previous.x1, previous.y2 - previous.y1)
    if distance > diagonal * .65:
        return -1.
    if iou < .15 and (intersection <= 0. or distance > diagonal * .50):
        return -1.
    return iou - distance / max(diagonal, .001) * .2


def is_background_peer(owner, peer):
    """True when peer is noticeably smaller or higher-bottomed (further back) than owner."""
    if not valid(owner) or not valid(peer):
        return False
    return area(peer) < .75 * area(owner) or peer.y2 < owner.y2 - .08


class PrimaryPersonTracker:
    """One owner per capture. Only a new tracker starts a new session."""
    MAX_GAP = 2.
    COLOUR_TOLERANCE = 58.
    RECOVERY_COLOUR_TOLERANCE = 48.
    DOMINANT_AREA_RATIO = 1.8
    DOMINANT_MIN_AREA = .08

    def __init__(self):
        self.box = None
        self.anchor_box = None
        self.colours = None
        self.last_seen = -math.inf
        self.last_sample = -math.inf
        self.locked_at = -math.inf
        self.recovering = False
        self.was_crossing = False
        self.pending = None
        self.others = ()

    @staticmethod
    def _blend_box(old, new, alpha):
        return replace(
            new,
            x1=old.x1 + alpha * (new.x1 - old.x1),
            y1=old.y1 + alpha * (new.y1 - old.y1),
            x2=old.x2 + alpha * (new.x2 - old.x2),
            y2=old.y2 + alpha * (new.y2 - old.y2),
        )

    def update(self, image, persons, timestamp):
        """Return (state, current person index). Indices always refer to this frame."""
        if not math.isfinite(timestamp) or timestamp <= self.last_sample:
            return 'ambiguous', None
        dt = timestamp - self.last_sample
        self.last_sample = timestamp
        candidates = [(i, box) for i, box in enumerate(persons) if valid(box)]

        if self.box is None:
            if not candidates:
                return 'waiting', None
            if len(candidates) == 1:
                index, box = candidates[0]
            else:
                # At a workstation, a colleague sitting or walking in the background
                # should not delay locking onto the clearly dominant foreground user.
                by_area = sorted(candidates, key=lambda item: area(item[1]), reverse=True)
                best_i, best_box = by_area[0]
                second_box = by_area[1][1]
                if (area(best_box) >= self.DOMINANT_MIN_AREA
                        and area(best_box) >= self.DOMINANT_AREA_RATIO * area(second_box)):
                    index, box = best_i, best_box
                else:
                    return 'ambiguous', None
            self.colours = _torso_colours(image, box)
            if self.colours is None:
                return 'waiting', None
            self.anchor_box = box
            self.locked_at = timestamp
            self.box = box
            self.last_seen = timestamp
            self.recovering = False
            self.was_crossing = False
            self.pending = None
            self.others = tuple(other for j, other in candidates if j != index)
            return 'tracked', index

        ranked = []
        previous_others = self.others if dt <= self.MAX_GAP else ()
        continuing_others = []
        long_gap = timestamp - self.last_seen > self.MAX_GAP
        recovering = self.recovering or long_gap
        tolerance = self.RECOVERY_COLOUR_TOLERANCE if (long_gap or self.was_crossing) else self.COLOUR_TOLERANCE

        for i, box in candidates:
            geometry = _body_match_score(self.box, box)
            if self.anchor_box is not None:
                anchor_geo = _body_match_score(self.anchor_box, box)
                if anchor_geo >= 0:
                    geometry = max(geometry, anchor_geo * .92)
            # An entrant's visible width can more than double between
            # detections while the frame edge is still clipping their body.
            if (geometry < 0 and not recovering and not previous_others and len(candidates) == 1
                    and (self.box.x1 <= .02 or self.box.x2 >= .98)
                    and overlap(self.box, box) >= .55 * area(self.box)
                    and .75 <= (box.y2 - box.y1) / (self.box.y2 - self.box.y1) <= 1.35):
                geometry = .25
            # At crossings an already observed passer-by cannot become
            # the owner just by moving into the previous owner's box.
            other_score = max((_body_match_score(other, box) for other in previous_others), default=-1.)
            if other_score >= 0 and other_score >= geometry - .10:
                if not (geometry >= .55 and area(box) >= .80 * area(self.box) and other_score <= geometry + .05):
                    continuing_others.append(box)
                    continue
            if geometry < 0:
                continue
            difference = torso_difference(image, box, self.colours)
            if difference > tolerance:
                continue
            ranked.append((geometry - difference / 160., difference, i))

        ranked.sort(reverse=True)
        index = None
        crossing_now = False
        if ranked:
            best = ranked[0][2]
            box = persons[best]
            if len(ranked) == 1 or ranked[0][0] - ranked[1][0] > .15:
                index = best
            # Only pause for heavy foreground overlap (someone crossing at comparable
            # depth/size in front of the owner). Background passersby walking behind
            # the foreground user do not pause tracking.
            if index is not None:
                for j, other in candidates:
                    if j == best or is_background_peer(box, other):
                        continue
                    if (overlap(box, other) > .65 * area(box)
                            and area(other) >= .65 * area(box)):
                        crossing_now = True
                        index = None
                        break

        need_confirm = long_gap or self.was_crossing
        if index is not None and need_confirm and (
                self.pending is None or dt > self.MAX_GAP or _body_match_score(self.pending, box) < 0):
            self.pending = box
            self.others = tuple(continuing_others)
            self.recovering = True
            return 'ambiguous', None

        if index is None:
            self.pending = None
            self.others = tuple(continuing_others)
            self.recovering = True
            if crossing_now:
                self.was_crossing = True
            occupied = any(
                overlap(self.box, other) > 0 and not is_background_peer(self.box, other)
                for _, other in candidates
            )
            return 'ambiguous' if (crossing_now or occupied) else 'missing', None

        # Adapt torso appearance smoothly only when no other person overlaps the owner,
        # allowing webcam auto-exposure warmup and slow ambient lighting drift without
        # ever absorbing a passer-by's colours.
        has_overlap = any(j != index and overlap(box, other) > 0 for j, other in candidates)
        if not has_overlap:
            sample = _torso_colours(image, box)
            if sample is not None:
                alpha = 0.25 if (timestamp - self.locked_at) <= 2.5 else 0.05
                self.colours = (1.0 - alpha) * self.colours + alpha * sample
            self.anchor_box = box if self.anchor_box is None else self._blend_box(self.anchor_box, box, 0.04)

        self.box = box
        self.last_seen = timestamp
        self.recovering = False
        self.was_crossing = False
        self.pending = None
        self.others = tuple(other for j, other in candidates if j != index)
        return 'tracked', index


def scope_interaction(observation):
    """Keep hand and phone evidence only where ownership is unambiguous."""
    o = observation
    owner = o.primary_body
    if not o.person_fresh:
        return replace(o, hands=(), phones=(), projected_phones=(), body_points=(),
                       torso_verified=o.torso_verified and o.has_primary)
    if owner is None or not o.frame_ok or not o.face_fresh:
        return replace(o, hands=(), phones=(), projected_phones=(), body_points=())
    peers = [p for i, p in enumerate(o.persons) if i != o.primary_person]
    foreground_peers = [p for p in peers if not is_background_peer(owner, p)]
    overlapping_peers = [p for p in peers if overlap(owner, p) > 0]

    def belongs(x, y):
        return owner.contains(x, y, .04) and not any(p.contains(x, y, .025) for p in foreground_peers)

    if foreground_peers and o.body_points:
        points = tuple((x, y, score if belongs(x, y) else 0.) for x, y, score in o.body_points)
        o = replace(o, body_points=points)
    if not o.has_primary:
        # A visible face competing for the owner's crop can also contaminate pose.
        points = () if any(owner.contains(*center(f)) for f in o.faces) else o.body_points
        return replace(o, hands=(), phones=(), projected_phones=(), body_points=points)
    # Only guard against an unexplained extra face when it actually falls inside
    # the primary user's box; a distant colleague peeking over a cubicle wall
    # outside the owner's box should not wipe the owner's hands or phone.
    for i, face in enumerate(o.faces):
        if i != o.primary_face and i not in o.filtered_faces and valid(face):
            fx, fy = center(face)
            if owner.contains(fx, fy, .04) and not any(p.contains(fx, fy) for p in peers):
                return replace(o, hands=(), phones=(), projected_phones=(), body_points=())

    hands = tuple(hand for hand in o.hands if hand and all(belongs(x, y) for x, y in hand))
    wrists = []
    if overlapping_peers and o.body_points:
        wrists = [(x, y) for x, y, score in o.body_points[9:11] if score >= .40]
        if wrists:
            tolerance = min(.14, .22 * math.dist((owner.x1, owner.y1), (owner.x2, owner.y2)))
            hands = tuple(hand for hand in hands if any(math.dist(hand[0], wrist) <= tolerance for wrist in wrists))
    # A phone on a stand or lying on the desk can be just outside the body.
    # Never expand ownership towards a second person, even a background peer.
    def near_desk(x, y):
        return (not peers and len(o.faces) == 1
                and owner.x1 - .12 <= x <= owner.x2 + .12
                and owner.y1 + .5 * (owner.y2 - owner.y1) <= y <= owner.y2 + .24)

    def owned(phone):
        if not valid(phone):
            return False
        x, y = center(phone)
        if near_desk(x, y):
            return True
        if not belongs(x, y):
            return False
        # A small background passer-by may be directly behind the phone.
        # Require contact with a hand matched to the primary user's wrist.
        if any(overlap(phone, p) >= .85 * area(phone) for p in peers):
            return bool(wrists) and any(phone.touches_hand(hand) for hand in hands)
        return True

    phones = tuple(filter(owned, o.phones))
    return replace(o, hands=hands, phones=phones, unassigned_phone=bool(o.phones and not phones),
                   projected_phones=tuple(filter(owned, o.projected_phones)))

"""Local phone attention. The detector, gaze map and hand crops refer to one frame."""
from collections import deque
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np

from .face_tracking import center, valid
from .perception import Box, Observation, PhoneAttention

GAZE_FILE = 'gazelle_pico_inout.onnx'
PUC_FILE = 'puc_l_48x48.onnx'
FUSION_FILE = 'phone_fusion.onnx'
FEATURES = ('detector', 'in_frame', 'peak', 'alignment', 'distance', 'contact',
            'puc', 'eyes_down', 'pitch', 'yaw_to_phone', 'vertical_offset', 'lateral_offset', 'eyes_up')


def session(path: Path, threads: int):
    import onnxruntime as ort
    if not path.is_file():
        raise FileNotFoundError(f'缺少手机判断模型 {path.name}。请使用完整的应用文件夹。')
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def expanded(box, scale_x, scale_y):
    x, y = center(box)
    w, h = scale_x * (box.x2 - box.x1) / 2, scale_y * (box.y2 - box.y1) / 2
    return Box(max(0., x-w), max(0., y-h), min(1., x+w), min(1., y+h))


def bounds(box, width, height):
    return (max(0, math.floor(box.x1 * width)), max(0, math.floor(box.y1 * height)),
            min(width, math.ceil(box.x2 * width)), min(height, math.ceil(box.y2 * height)))


def near_ear(phone, face, body):
    """Exclude a handset alongside the cheek, including when no fingers are visible."""
    x, y = center(phone)
    fx, fy = center(face)
    width, height = face.x2 - face.x1, face.y2 - face.y1
    dx = abs(x - fx) / width
    gap = max(face.x1 - phone.x2, phone.x1 - face.x2, 0.)
    if dx < .32 or dx > 1.25 or abs(y - fy) > .62 * height or gap >= .18 * width:
        return False
    for ex, ey, score in body[3:5]:
        if score >= .5 and phone.contains(ex, ey, .025):
            return True
    return dx >= .43 and phone.y1 < fy + .18 * height and phone.y2 > fy - .18 * height


def associated_hand(points, target):
    if not points:
        return None
    xs, ys = zip(*points)
    hand = Box(min(xs), min(ys), max(xs), max(ys))
    if not valid(hand):
        return None
    if not target.touches_hand(points):
        return None
    return hand


@dataclass(frozen=True)
class PhoneSample:
    target: Box
    gaze_point: tuple[float, float]
    in_frame: float
    peak: float
    alignment: float
    distance: float
    contact: bool
    holding: float | None
    eyes_down: float
    at_ear: bool
    pitch: float
    yaw_to_phone: float
    vertical_offset: float
    lateral_offset: float
    eyes_up: float

    def features(self):
        return (self.target.score, self.in_frame, self.peak, self.alignment, self.distance,
                float(self.contact), self.holding if self.holding is not None else -1., self.eyes_down,
                self.pitch, self.yaw_to_phone, self.vertical_offset, self.lateral_offset, self.eyes_up)


def relative_pose(feature, phone):
    fx, fy = center(feature.box)
    x, y = center(phone)
    return (feature.pitch or 0., (feature.yaw or 0.) * (1 if x >= fx else -1),
            (y - fy) / (feature.box.y2 - feature.box.y1),
            abs(x - fx) / (feature.box.x2 - feature.box.x1))


def gaze_metrics(heatmap, phone):
    """Return local/global peak ratio and distance beyond the phone, in frame units."""
    h, w = heatmap.shape
    iy, ix = np.unravel_index(heatmap.argmax(), heatmap.shape)
    peak = float(heatmap[iy, ix])
    x, y = (float(ix) + .5) / w, (float(iy) + .5) / h
    left, top, right, bottom = bounds(phone, w, h)
    if left >= right or top >= bottom:
        raise ValueError('Empty target region')
    alignment = float(heatmap[top:bottom, left:right].max()) / max(peak, 1e-6)
    distance = math.hypot(max(phone.x1 - x, x - phone.x2, 0.), max(phone.y1 - y, y - phone.y2, 0.))
    return (x, y), peak, alignment, distance


def decide(sample: PhoneSample, learned_score: float) -> tuple[bool | None, str]:
    """Precision gates stay active even with a learned score. Contact is optional."""
    s = sample
    if s.at_ear:
        return False, 'ear'
    if not all(map(math.isfinite, s.features())) or not 0. <= learned_score <= 1.:
        return None, 'weak'
    if s.in_frame < .5:
        return False, 'outside'
    if s.peak < .05:
        return None, 'weak'
    if s.distance > .065 or s.alignment < .55:
        return False, 'away'
    # The far eye is usually occluded at profile angles. A projected peak
    # alone cannot reliably separate nearby desk objects under foreshortening.
    if abs(s.yaw_to_phone) > 60.:
        return None, 'side'
    # A strong upward glance while holding a phone well below the face
    # contradicts the scene model. Allow for eyes compensating a bowed head.
    if s.vertical_offset > .75 and s.pitch < 20. and s.eyes_up > .35 and s.eyes_down < .10:
        return None, 'conflict'
    held = s.contact and s.holding is not None and s.holding >= .65
    if s.alignment < (.73 if held else .84) or s.distance > (.042 if held else .025):
        return None, 'ambiguous'
    if s.target.score < (.40 if held or learned_score >= .70 else .50):
        return None, 'weak'
    if learned_score < .55:
        return None, 'ambiguous'
    return True, 'held' if held else 'looking'


class PhoneAttentionEngine:
    """CPU inference only, on a worker. No online downloads or persistent frames."""
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.gaze = session(model_dir / GAZE_FILE, min(4, max(1, (os.cpu_count() or 4) // 2)))
        self.puc = session(model_dir / PUC_FILE, 1)
        self.fusion = session(model_dir / FUSION_FILE, 1)
        if self.fusion.get_modelmeta().description != ','.join(FEATURES):
            raise ValueError('手机融合模型与本版本的输入特征不匹配。')

    def _gaze(self, bgr, face):
        # This particular distilled export embeds BGR -> RGB and normalisation.
        # Passing a /255 image like PUC's input silently destroys the gaze signal.
        head = expanded(face, 1.2, 1.25)
        image = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
        inputs = {'image_bgr': np.ascontiguousarray(image.transpose(2, 0, 1)[None], np.float32),
                  'bboxes_x1y1x2y2': np.array([[[head.x1, head.y1, head.x2, head.y2]]], np.float32)}
        maps, scores = self.gaze.run(['heatmap', 'inout'], inputs)
        if (maps.shape != (1, 64, 64) or scores.shape != (1,) or not np.isfinite(maps).all()
                or not 0. <= scores[0] <= 1.):
            raise ValueError('Invalid Gaze-LLE output')
        return maps[0], float(scores[0])

    def _holding(self, bgr, hands):
        crops = []
        for hand in hands[:2]:
            left, top, right, bottom = bounds(expanded(hand, 2.5, 2.5), bgr.shape[1], bgr.shape[0])
            if min(right - left, bottom - top) < 12:
                continue
            crops.append(cv2.resize(bgr[top:bottom, left:right], (48, 48))[:, :, ::-1])
        if not crops:
            return None
        batch = np.ascontiguousarray(np.stack(crops).transpose(0, 3, 1, 2), np.float32) / 255.
        probs, = self.puc.run(['probabilities'], {'images': batch})
        if probs.shape != (len(crops), 3) or not np.isfinite(probs).all():
            raise ValueError('Invalid PUC output')
        # PUC uses independent sigmoid probabilities, not a categorical softmax.
        return max(float(max(row[1:])) if np.argmax(row) else 0. for row in probs)

    def measure(self, image, o: Observation):
        face = o.faces[o.primary_face if o.primary_face is not None else 0]
        heatmap, in_frame = self._gaze(image, face)
        for phone in sorted(o.phones, key=lambda p: -p.score)[:4]:
            if not valid(phone) or not .0 < phone.score <= 1.:
                continue
            gaze, peak, alignment, distance = gaze_metrics(heatmap, phone)
            hands = [box for hand in o.hands if (box := associated_hand(hand, phone))]
            contact = bool(hands) or replace(o, phones=(phone,)).phone_near_hand
            yield PhoneSample(phone, gaze, in_frame, peak, alignment, distance, contact,
                              self._holding(image, hands), o.eyes_down, near_ear(phone, face, o.body_points),
                              *relative_pose(o.primary_features, phone), o.primary_features.eyes_up)

    def classify(self, sample):
        data = np.array([sample.features()], dtype=np.float32)
        score = float(self.fusion.run(['probabilities'], {'features': data})[0][0, 1])
        return decide(sample, score)

    def analyze(self, image, o: Observation):
        started = time.perf_counter()
        feature = o.primary_features
        if not (o.frame_ok and o.phone_fresh and o.has_primary and feature and feature.gaze_visible
                and valid(feature.box)):
            return PhoneAttention(o.timestamp, o.primary_id, None, 'face')
        if o.unassigned_phone:
            return PhoneAttention(o.timestamp, o.primary_id, None, 'unassigned')
        if not o.phones:
            return PhoneAttention(o.timestamp, o.primary_id, False, 'no_phone')
        results = []
        for sample in self.measure(image, o):
            active, reason = self.classify(sample)
            result = PhoneAttention(o.timestamp, o.primary_id, active, reason, sample.target,
                                    sample.gaze_point, sample.alignment, sample.in_frame, sample.holding)
            results.append(result)
        if not results:
            return PhoneAttention(o.timestamp, o.primary_id, None, 'weak')
        best = max(results, key=lambda r: (r.active is True, r.alignment, r.target.score))
        return replace(best, elapsed_ms=(time.perf_counter()-started)*1000)


class PhoneUseWindow:
    """Consume distinct detector captures, independent of face/UI refresh rates."""
    def __init__(self):
        self.samples = deque(maxlen=12)
        self.last = None
        self.target = None
        self.confirmed = False

    def update(self, sample: PhoneAttention):
        last = self.last
        if last is not None and sample.owner == last.owner and sample.timestamp <= last.timestamp:
            return last
        if (last is None or last.owner != sample.owner or sample.timestamp - last.timestamp > .8
                or (self.target and sample.target and not self.target.same_device(sample.target))
                or sample.reason in {'ear', 'face', 'model', 'no_phone', 'owner', 'unassigned'}):
            self.samples.clear()
            self.confirmed = False
            self.target = None
        if sample.target:
            self.target = sample.target
        while self.samples and sample.timestamp - self.samples[0][0] > 1.1:
            self.samples.popleft()
        self.samples.append((sample.timestamp, sample.active))
        positives = sum(v is True for _, v in self.samples)
        if len(self.samples) < 3 or positives <= .30 * len(self.samples):
            self.confirmed = False
        if (len(self.samples) >= 3 and positives >= .75 * len(self.samples)
                and self.samples[-1][0] - self.samples[0][0] >= .45):
            self.confirmed = True
        # Do not integrate, or remind from, a frame with no supporting evidence.
        if sample.active and not self.confirmed:
            sample = replace(sample, active=None, reason='confirming')
        self.last = sample
        return sample

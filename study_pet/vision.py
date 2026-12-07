"""Local CPU vision. Imported in the sensor process, never by the pet painter."""
import math
import os
from pathlib import Path
from dataclasses import replace
import threading
import time

import cv2
import numpy as np

from .perception import Box, FaceFeatures, Observation

MODEL_DIR=Path(__file__).resolve().parents[1]/'assets'/'models'
PHONE_MIN_SCORE = .38
PERSON_MIN_SCORE = .40
LOW_LIGHT_TRIGGER = 58.0
LOW_LIGHT_FLOOR = 4.0
_THREAD_LOCAL = threading.local()


def _get_clahe():
    clahe = getattr(_THREAD_LOCAL, 'clahe', None)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        _THREAD_LOCAL.clahe = clahe
    return clahe


def enhance_low_light(bgr):
    """Boost dim desk-lamp frames for inference without altering preview frames or covered cameras."""
    if bgr is None or bgr.size == 0 or bgr.ndim != 3:
        return bgr
    sample = bgr[::4, ::4] if bgr.shape[0] >= 16 and bgr.shape[1] >= 16 else bgr
    mean_luma = float(sample.mean())
    if mean_luma >= LOW_LIGHT_TRIGGER or mean_luma <= LOW_LIGHT_FLOOR:
        return bgr
    gamma = max(0.42, min(0.82, math.log(92.0 / 255.0) / math.log(max(mean_luma, 1.0) / 255.0)))
    lut = np.clip(np.rint(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0), 0, 255).astype(np.uint8)
    lifted = cv2.LUT(bgr, lut)
    ycrcb = cv2.cvtColor(lifted, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = _get_clahe().apply(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _decode_class(output,width,height,ratio,pad_x,pad_y,category,threshold):
    rows=np.asarray(output)[0]
    if rows.shape[0]!=84:raise ValueError('Unexpected phone detector output')
    rows=rows.T
    scores=rows[:,4+category]
    # A different class must not be promoted to 'phone' merely because its
    # phone score also exceeds the threshold.
    selected=(scores>=threshold)&(rows[:,4:].argmax(axis=1)==category)
    boxes=[];confidences=[]
    for row,score in zip(rows[selected],scores[selected]):
        cx,cy,w,h=map(float,row[:4])
        x1=max(0.,min(float(width),(cx-w/2-pad_x)/ratio))
        y1=max(0.,min(float(height),(cy-h/2-pad_y)/ratio))
        x2=max(0.,min(float(width),(cx+w/2-pad_x)/ratio))
        y2=max(0.,min(float(height),(cy+h/2-pad_y)/ratio))
        if x2-x1<5 or y2-y1<8:continue
        boxes.append([x1,y1,x2-x1,y2-y1]);confidences.append(float(score))
    if not boxes:return ()
    keep=cv2.dnn.NMSBoxes(boxes,confidences,threshold,.45)
    return tuple(Box(boxes[i][0]/width,boxes[i][1]/height,
                     (boxes[i][0]+boxes[i][2])/width,(boxes[i][1]+boxes[i][3])/height,confidences[i])
                 for i in np.asarray(keep).reshape(-1))


def decode_phones(output,width,height,ratio,pad_x,pad_y,threshold=PHONE_MIN_SCORE):
    return _decode_class(output,width,height,ratio,pad_x,pad_y,67,threshold)


def decode_persons(output,width,height,ratio,pad_x,pad_y,threshold=PERSON_MIN_SCORE):
    """Person boxes assist occupancy, never identity or liveness verification."""
    return _decode_class(output,width,height,ratio,pad_x,pad_y,0,threshold)


def decode_yolo26(output, width, height, ratio, pad_x, pad_y):
    """Decode the end-to-end YOLO26 Detect output [batch, detections, 6]."""
    output = np.asarray(output)
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 6:
        raise ValueError('Unexpected YOLO26 detection output')

    phones, persons = [], []
    for x1, y1, x2, y2, score, category in output[0]:
        if category == 67 and PHONE_MIN_SCORE <= score <= 1.:
            boxes = phones
        elif category == 0 and PERSON_MIN_SCORE <= score <= 1.:
            boxes = persons
        else:
            continue
        if not np.isfinite([x1, y1, x2, y2]).all():
            continue
        x1 = max(0., min(width, (float(x1) - pad_x) / ratio))
        y1 = max(0., min(height, (float(y1) - pad_y) / ratio))
        x2 = max(0., min(width, (float(x2) - pad_x) / ratio))
        y2 = max(0., min(height, (float(y2) - pad_y) / ratio))
        if x2 - x1 >= 5 and y2 - y1 >= 8:
            boxes.append(Box(x1/width, y1/height, x2/width, y2/height, float(score)))
    return tuple(phones), tuple(persons)


class PhoneDetector:
    def __init__(self,path=MODEL_DIR/'phone_yolov8s.onnx',*,slice_phones=False,slice_budget=None):
        if not Path(path).is_file():
            raise FileNotFoundError(f'缺少检测模型 {Path(path).name}。请使用完整的应用文件夹。')
        import onnxruntime as ort
        options=ort.SessionOptions()
        options.intra_op_num_threads=min(4,max(2,(os.cpu_count() or 4)//2))
        options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        self.slice_phones = slice_phones
        self.slice_budget = slice_budget
        input_info=self.session.get_inputs()[0]
        self.input_name=input_info.name;self.size=int(input_info.shape[2])
        output_shape = self.session.get_outputs()[0].shape
        self.end_to_end = len(output_shape) == 3 and output_shape[-1] == 6
        if not self.end_to_end and (len(output_shape) != 3 or output_shape[1] != 84):
            raise ValueError(f'Unsupported detection output: {output_shape}')

    def detect(self,bgr):
        return self.detect_objects(bgr)[0]

    def detect_objects(self, bgr, *, original_image=None, select_person=None):
        """Return normalized boxes, optionally slicing the same frame before resizing."""
        started = time.perf_counter()
        phones, persons = self._detect_frame(bgr)
        if select_person is None:
            person = persons[0] if len(persons) == 1 else None
        else:
            person = select_person(persons)
        if not self.slice_phones or person is None:
            return phones, persons
        # The crop uses the same model input size. Leave roughly another
        # full pass of time in the live cycle before starting it.
        if self.slice_budget is not None and time.perf_counter() - started > self.slice_budget / 2:
            return phones, persons
        source = bgr if original_image is None else original_image
        return self._phones_with_slice(source, person, phones), persons

    def _detect_frame(self,bgr):
        bgr = enhance_low_light(bgr)
        h,w=bgr.shape[:2];ratio=min(self.size/w,self.size/h)
        nw,nh=round(w*ratio),round(h*ratio)
        left,top=(self.size-nw)//2,(self.size-nh)//2
        image=np.full((self.size,self.size,3),114,dtype=np.uint8)
        image[top:top+nh,left:left+nw]=cv2.resize(bgr,(nw,nh),interpolation=cv2.INTER_LINEAR)
        tensor=np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.
        output=self.session.run(None,{self.input_name:tensor})[0]
        if self.end_to_end:
            return decode_yolo26(output, w, h, ratio, left, top)
        return (decode_phones(output,w,h,ratio,left,top),decode_persons(output,w,h,ratio,left,top))

    def _phones_with_slice(self, bgr, person, full_phones):
        """Use one SAHI crop around the torso and nearby desk per full-frame pass."""
        height, width = bgr.shape[:2]
        long_edge = max(width, height)
        person_width = (person.x2 - person.x1) * width
        person_height = (person.y2 - person.y1) * height
        # Leave room for hands beside the torso while keeping at least ~1.4x zoom.
        body_span = max(1.5 * person_width, .65 * person_height)
        side = max(1, round(min(.70 * long_edge, max(.45 * long_edge, body_span))))
        crop_width, crop_height = min(width, side), min(height, side)
        center_x = (person.x1 + person.x2) * width / 2
        center_y = person.y1 * height + .62 * person_height
        left = max(0, min(width - crop_width, round(center_x - crop_width / 2)))
        top = max(0, min(height - crop_height, round(center_y - crop_height / 2)))
        right, bottom = left + crop_width, top + crop_height
        local_phones, _ = self._detect_frame(bgr[top:bottom, left:right])

        slice_phones = []
        for phone in local_phones:
            # The whole frame covers cut edges of the slice. A box clipped by
            # a slice boundary shouldn't replace a complete full-frame box.
            if ((left > 0 and phone.x1 == 0.) or (right < width and phone.x2 == 1.)
                    or (top > 0 and phone.y1 == 0.) or (bottom < height and phone.y2 == 1.)):
                continue
            slice_phones.append(Box((left + phone.x1 * crop_width) / width,
                                    (top + phone.y1 * crop_height) / height,
                                    (left + phone.x2 * crop_width) / width,
                                    (top + phone.y2 * crop_height) / height, phone.score))

        phones = full_phones + tuple(slice_phones)
        if not full_phones or not slice_phones:
            return phones
        rectangles = [(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1) for box in phones]
        keep = cv2.dnn.NMSBoxes(rectangles, [box.score for box in phones], 0., .5)
        return tuple(phones[i] for i in np.asarray(keep).reshape(-1))


def face_measurements(landmarks,matrix,bgr,box):
    """Scalar quality/pose summaries only; raw landmarks are not persisted."""
    height,width=bgr.shape[:2]
    if len(landmarks)<387:
        return dict(quality_ok=False,quality_reason='面部关键点不完整')
    yaw=pitch=roll=None
    if matrix is not None:
        rotation=np.asarray(matrix,dtype=np.float64)[:3,:3].copy()
        norms=np.linalg.norm(rotation,axis=0)
        if np.all(norms>1e-6):
            rotation/=norms
            angles=cv2.RQDecomp3x3(rotation)[0]
            # Camera coordinates have downward y; relative x rotation is a
            # pitch signal. A neutral side-view is calibrated by the user.
            pitch,yaw,roll=(float(v) for v in angles)
            pitch=(pitch+180)%360-180
    left=abs(landmarks[263].x-landmarks[362].x)
    right=abs(landmarks[133].x-landmarks[33].x)
    def distance(i,j):
        a=landmarks[i];b=landmarks[j]
        return float(np.linalg.norm([a.x-b.x,(a.y-b.y)*height/width,a.z-b.z]))
    left_geo=distance(334,386)/max(.005,distance(263,362))
    right_geo=distance(105,159)/max(.005,distance(33,133))
    geometry=(left_geo*left+right_geo*right)/max(.001,left+right)
    x1=max(0,int(box.x1*width));x2=min(width,int(box.x2*width))
    y1=max(0,int(box.y1*height));y2=min(height,int(box.y2*height))
    crop=bgr[y1:y2,x1:x2]
    reason=''
    if crop.size==0 or x2-x1<48 or y2-y1<60:reason='面部太小，请调整距离'
    else:
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        brightness=float(gray.mean());sharpness=float(cv2.Laplacian(gray,cv2.CV_64F).var())
        if not 25<=brightness<=235:reason='面部光线不足或过曝'
        elif sharpness<12:reason='眉眼画面模糊'
        elif yaw is None or pitch is None:reason='头部角度暂不可用'
        elif abs(yaw)>72 or abs(pitch)>65 or max(left,right)<.012:reason='侧转或遮挡过大，眉眼信息不足'
    return dict(yaw=yaw,pitch=pitch,roll=roll,quality_ok=not reason,quality_reason=reason,
        brow_geometry=geometry,left_visibility=left,right_visibility=right)


class VisionEngine:
    def __init__(self,model_dir=MODEL_DIR,include_phone=True,*,
                 detector_file='phone_yolov8s.onnx',slice_phones=False):
        import mediapipe as mp
        self.mp=mp;self.face=None;self.hand=None;self.phone=None;self.warnings=[]
        cv2.setNumThreads(2)
        for name,label in [('face_landmarker.task','面部检测'),('hand_landmarker.task','手部检测')]:
            if not (model_dir/name).is_file():raise FileNotFoundError(f'{label}模型缺失，请重新安装完整的应用文件夹。')
        # Read model buffers so MediaPipe can run from Chinese Windows paths.
        base=mp.tasks.BaseOptions;vision=mp.tasks.vision
        try:
            if include_phone:self.phone=PhoneDetector(model_dir/detector_file,slice_phones=slice_phones)
            self.face=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=base(model_asset_buffer=(model_dir/'face_landmarker.task').read_bytes()),
                running_mode=vision.RunningMode.VIDEO,num_faces=4,output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                min_face_detection_confidence=.45,min_face_presence_confidence=.45,min_tracking_confidence=.45))
            self.hand=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=base(model_asset_buffer=(model_dir/'hand_landmarker.task').read_bytes()),
                running_mode=vision.RunningMode.VIDEO,num_hands=4,
                min_hand_detection_confidence=.5,min_hand_presence_confidence=.5,min_tracking_confidence=.5))
        except Exception:
            self.close();raise
        self._timestamp=-1

    def analyze(self,bgr,timestamp=None):
        started=time.monotonic();now=started if timestamp is None else timestamp
        phones,persons=self.phone.detect_objects(bgr) if self.phone is not None else ((),())
        phone_ms=(time.monotonic()-started)*1000
        rgb,observation=self.analyze_features(bgr,now)
        return rgb,replace(observation,phones=phones,persons=persons,person_fresh=self.phone is not None,phone_ms=phone_ms,
            inference_ms=(time.monotonic()-started)*1000)

    def analyze_person_features(self, bgr, timestamp, person):
        """Give the face/hand models the owner's crop; publish full-frame coordinates."""
        height, width = bgr.shape[:2]
        pad_x = .15 * (person.x2 - person.x1)
        pad_y = .08 * (person.y2 - person.y1)
        left = max(0, math.floor((person.x1 - pad_x) * width))
        right = min(width, math.ceil((person.x2 + pad_x) * width))
        top = max(0, math.floor((person.y1 - pad_y) * height))
        bottom = min(height, math.ceil((person.y2 + pad_y) * height))
        _, obs = self.analyze_features(bgr[top:bottom, left:right], timestamp)

        def frame_point(x, y):
            return (left + x * (right-left)) / width, (top + y * (bottom-top)) / height

        boxes = tuple(Box(*frame_point(b.x1, b.y1), *frame_point(b.x2, b.y2), b.score) for b in obs.faces)
        hands = tuple(tuple(frame_point(x, y) for x, y in hand) for hand in obs.hands)
        features = tuple(replace(f, box=b) for f, b in zip(obs.face_features, boxes))
        return replace(obs, faces=boxes, hands=hands, face_features=features)

    def analyze_features(self,bgr,timestamp=None):
        """Face and hand tracking never waits for the phone model."""
        started=time.monotonic();now=started if timestamp is None else timestamp
        stamp=max(self._timestamp+1,int(now*1000));self._timestamp=stamp
        work_bgr=enhance_low_light(bgr)
        rgb=cv2.cvtColor(work_bgr,cv2.COLOR_BGR2RGB)
        image=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=rgb)
        face_started=time.monotonic()
        faces=self.face.detect_for_video(image,stamp)
        face_ms=(time.monotonic()-face_started)*1000
        hand_started=time.monotonic()
        hands=self.hand.detect_for_video(image,stamp)
        hand_ms=(time.monotonic()-hand_started)*1000
        face_boxes=[];features=[]
        for index,landmarks in enumerate(faces.face_landmarks):
            xs=[p.x for p in landmarks];ys=[p.y for p in landmarks]
            face_boxes.append(Box(max(0.,min(xs)),max(0.,min(ys)),min(1.,max(xs)),min(1.,max(ys))))
            categories=faces.face_blendshapes[index] if index<len(faces.face_blendshapes) else ()
            matrices=getattr(faces,'facial_transformation_matrixes',())
            measurements=face_measurements(landmarks,matrices[index] if index<len(matrices) else None,work_bgr,face_boxes[-1])
            features.append(FaceFeatures(face_boxes[-1],tuple((item.category_name,float(item.score)) for item in categories),**measurements))
        single=features[0] if len(features)==1 else None
        score=single.brow_score if single is not None else 0.
        down=single.eyes_down if single is not None else 0.
        hand_points=tuple(tuple((p.x,p.y) for p in hand) for hand in hands.hand_landmarks)
        return rgb,Observation(now,(),hand_points,tuple(face_boxes),score,down,
            (time.monotonic()-started)*1000,face_ms=face_ms,hand_ms=hand_ms,
            face_features=tuple(features),brow_valid=single is not None and single.brow_valid,
            frame_ok=15<float(cv2.cvtColor(work_bgr,cv2.COLOR_BGR2GRAY).mean())<245)

    def close(self):
        for detector in (self.face,self.hand):
            if detector is not None:detector.close()
        self.face=None;self.hand=None;self.phone=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

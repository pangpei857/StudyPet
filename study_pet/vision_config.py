"""The single offline camera pipeline. Safe to import in the Qt process."""

VISION_LABEL = 'YOLO26s + RTMPose-s'
DETECTOR_FILE = 'phone_yolo26s.onnx'
RTMPOSE_FILE = 'rtmpose_s_body7.onnx'

# COCO-17 display order and preview visibility threshold.
BODY_POINT_MIN_SCORE = .4
BODY_LINKS = ((0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (6, 8),
              (7, 9), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
              (12, 14), (13, 15), (14, 16))

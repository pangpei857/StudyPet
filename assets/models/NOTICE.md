# Local vision model sources

- Object detector: Ultralytics YOLO26s from the official
  [v8.4.0 release](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt),
  exported with Ultralytics 8.4.218 to FP32 ONNX (640×640, opset 17).
  The one-to-many head emits raw boxes for person and cell phone detection.
  The app applies class-specific CPU NMS. See ULTRALYTICS-LICENSE.txt.
- Gaze target estimation: [Gaze-LLE](https://github.com/fkryan/gazelle)
  by Fiona Ryan et al. The HGNetV2 Pico distilled in/out export and the
  PUC-L 48×48 hand classifier come from the
  [PUC ONNX release](https://github.com/PINTO0309/PUC/releases/tag/onnx)
  by Katsuya Hyodo. See `GAZELLE-LICENSE.txt` and `PUC-LICENSE.txt`.
  PUC supplies an auxiliary hand cue. Its scores alone cannot establish gaze.
- Phone fusion: a local LightGBM model exported by `tools/train_phone_fusion.py`.
  The numeric inputs in `tools/phone_fusion_samples.csv` were derived from
  [COCO 2017](https://cocodataset.org/#download) training and validation images. Looking at
  the phone was labelled separately for this project from visible cues.
  COCO does not supply these gaze labels. See `docs/手机使用判断.md` for limitations.
- Face landmarks and blendshapes: Google's MediaPipe Face Landmarker,
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- Hand landmarks: Google's MediaPipe Hand Landmarker,
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
- Body pose: OpenMMLab RTMPose-s Body7 (COCO-17), the `end2end.onnx`
  from the official `rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504`
  SDK export in https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose.
  The SDK preprocessing parameters are applied by the app, and the OpenMMLab
  license is included as `MMPOSE-LICENSE.txt`.

Downloaded file hashes and byte counts are recorded in `manifest.json`.
Runtime packages retain their bundled license and metadata files in the complete
application folder. The vision models run locally from the packaged assets.
The vision pipeline does not download models or upload camera frames at runtime.

Estimated gaze, hand contact and brow changes are fallible cues. They cannot
determine the purpose of a phone interaction or diagnose feelings or health.
Use one person in the frame and calibrate the neutral brow baseline if needed.

Prepare YOLO26s, gaze, hand and pose models in a separate export environment
with the following command after the local fusion and audio files are present.

    python -m tools.prepare_vision_models --export-yolo26 --prepare-attention --prepare-pose

The packaged application loads ONNX files directly and needs no PyTorch,
Ultralytics or LightGBM Python installation.

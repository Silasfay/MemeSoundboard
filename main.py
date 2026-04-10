import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import urllib.request

model_path = "pose_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading pose model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
        model_path
    )

face_model_path = "face_landmarker.task"
if not os.path.exists(face_model_path):
    print("Downloading face model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        face_model_path
    )

pose_detector = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path)
    )
)

face_detector = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=face_model_path)
    )
)

seg_options = vision.ImageSegmenterOptions(
    base_options=python.BaseOptions(model_asset_path="selfie_segmenter.tflite"),
    output_category_mask=True
)
segmenter = vision.ImageSegmenter.create_from_options(seg_options)

background = cv2.imread("background.png")

LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

def both_hands_up(landmarks):
    lw = landmarks[LEFT_WRIST].y
    rw = landmarks[RIGHT_WRIST].y
    ls = landmarks[LEFT_SHOULDER].y
    rs = landmarks[RIGHT_SHOULDER].y
    return lw < ls and rw < rs

def get_face_bbox(frame, face_landmarks):
    h, w = frame.shape[:2]
    xs = [lm.x * w for lm in face_landmarks]
    ys = [lm.y * h for lm in face_landmarks]
    padding = 40
    x1 = max(0, int(min(xs)) - padding)
    x2 = min(w, int(max(xs)) + padding)
    y1 = max(0, int(min(ys)) - padding)
    y2 = min(h, int(max(ys)) + padding)
    return x1, y1, x2, y2

def composite_face_on_background(frame, seg_mask, bbox, bg):
    bg = bg.copy()
    bh, bw = bg.shape[:2]
    x1, y1, x2, y2 = bbox

    # crop face region from frame and mask
    face_crop = frame[y1:y2, x1:x2]
    mask_crop = seg_mask[y1:y2, x1:x2]

    # clean up mask — 1 = person, 0 = background
    person_mask = (mask_crop == 0).astype(np.uint8) * 255
    person_mask = cv2.GaussianBlur(person_mask, (15, 15), 0)

    # resize face and mask to fit background
    face_size = int(bw * 0.35)
    fh = int((y2 - y1) * face_size / (x2 - x1))
    face_resized = cv2.resize(face_crop, (face_size, fh))
    mask_resized = cv2.resize(person_mask, (face_size, fh))

    # position on background — center top area
    px = (bw - face_size) // 2
    py = int(bh * 0.08)
    px2 = min(px + face_size, bw)
    py2 = min(py + fh, bh)

    face_resized = face_resized[:py2-py, :px2-px]
    mask_resized = mask_resized[:py2-py, :px2-px]

    # blend using mask
    alpha = mask_resized[:, :, np.newaxis] / 255.0
    bg_region = bg[py:py2, px:px2]
    blended = (face_resized * alpha + bg_region * (1 - alpha)).astype(np.uint8)
    bg[py:py2, px:px2] = blended

    return bg

cap = cv2.VideoCapture(0)
print("Ready! Raise both hands for ABSOLUTE CINEMA. Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    pose_results = pose_detector.detect(mp_image)
    face_results = face_detector.detect(mp_image)

    hands_up = False
    if pose_results.pose_landmarks:
        hands_up = both_hands_up(pose_results.pose_landmarks[0])

    if hands_up and face_results.face_landmarks:
        # run segmentation
        seg_result = segmenter.segment(mp_image)
        seg_mask = seg_result.category_mask.numpy_view()

        bbox = get_face_bbox(frame, face_results.face_landmarks[0])
        output = composite_face_on_background(frame, seg_mask, bbox, background)
        cv2.imshow("MemeHands", output)

        print(f"hands_up: {hands_up} | face detected: {len(face_results.face_landmarks) > 0}")

    if hands_up and face_results.face_landmarks:
        seg_result = segmenter.segment(mp_image)
        seg_mask = seg_result.category_mask.numpy_view()
        print(f"seg_mask unique values: {np.unique(seg_mask)}")

        bbox = get_face_bbox(frame, face_results.face_landmarks[0])
        print(f"bbox: {bbox}")

        output = composite_face_on_background(frame, seg_mask, bbox, background)
        cv2.imshow("MemeHands", output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # normal feed with grayscale when hands up would go here if needed
    if pose_results.pose_landmarks:
        for lm in pose_results.pose_landmarks[0]:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    cv2.imshow("MemeHands", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
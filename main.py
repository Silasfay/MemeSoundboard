import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import urllib.request
import time

last_capture_time = 0
CAPTURE_COOLDOWN = 3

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

def composite_face_on_background(frame, seg_mask, bbox, face_landmarks_list, bg):
    bg = bg.copy()
    bh, bw = bg.shape[:2]
    x1, y1, x2, y2 = bbox

    face_crop = frame[y1:y2, x1:x2]
    fh, fw = face_crop.shape[:2]

    # grayscale the face to match the black and white background
    face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    face_gray_bgr = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2BGR)

    # match brightness to the background region where face will go
    face_size = int(bw * 0.35)
    fh_resized = int(fh * face_size / fw)
    face_resized = cv2.resize(face_gray_bgr, (face_size, fh_resized))

    px = (bw - face_size) // 2
    py = int(bh * 0.08)
    px2 = min(px + face_size, bw)
    py2 = min(py + fh_resized, bh)
    face_resized = face_resized[:py2-py, :px2-px]

    # match brightness of face to background region
    bg_region = bg[py:py2, px:px2]
    bg_mean = np.mean(bg_region)
    face_mean = np.mean(face_resized)
    if face_mean > 0:
        face_resized = np.clip(face_resized * (bg_mean / face_mean), 0, 255).astype(np.uint8)

    # build face oval mask from landmarks
    h, w = frame.shape[:2]
    FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
    oval_pts = []
    for idx in FACE_OVAL:
        lm = face_landmarks_list[idx]
        px_pt = int(lm.x * w) - x1
        py_pt = int(lm.y * h) - y1
        oval_pts.append([px_pt, py_pt])
    oval_pts = np.array(oval_pts, dtype=np.int32)

    face_mask = np.zeros((fh, fw), dtype=np.uint8)
    cv2.fillPoly(face_mask, [oval_pts], 255)
    face_mask = cv2.GaussianBlur(face_mask, (21, 21), 0)

    mask_resized = cv2.resize(face_mask, (px2-px, py2-py))
    alpha = mask_resized[:, :, np.newaxis] / 255.0

    blended = (face_resized * alpha + bg_region * (1 - alpha)).astype(np.uint8)
    bg[py:py2, px:px2] = blended

    return bg

cap = cv2.VideoCapture(0)
print("Ready! Raise both hands to capture. Press Q to quit")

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
        seg_result = segmenter.segment(mp_image)
        seg_mask = seg_result.category_mask.numpy_view()
        bbox = get_face_bbox(frame, face_results.face_landmarks[0])
        output = composite_face_on_background(frame, seg_mask, bbox, face_results.face_landmarks[0], background)   
         
        now = time.time()
        if now - last_capture_time > CAPTURE_COOLDOWN:
            filename = f"capture_{int(now)}.png"
            cv2.imwrite(filename, output)
            print(f"Saved {filename}")
            last_capture_time = now

        cv2.imshow("MemeHands", output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    if pose_results.pose_landmarks:
        for lm in pose_results.pose_landmarks[0]:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    cv2.imshow("MemeHands", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
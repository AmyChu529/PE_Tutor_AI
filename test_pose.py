import cv2
import mediapipe as mp
import os
import urllib.request
import threading

model_path = 'pose_landmarker.task'
if not os.path.exists(model_path):
    print('下載模型中...')
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
        model_path
    )
    print('下載完成')

latest_result = None
latest_frame = None
lock = threading.Lock()


def on_result(result, output_image, timestamp_ms):
    global latest_result
    with lock:
        latest_result = result


BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=on_result
)

cap = cv2.VideoCapture(0)
print('攝影機開啟，按 q 離開')
timestamp = 0

with PoseLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp += 1
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        landmarker.detect_async(mp_image, timestamp)

        with lock:
            result = latest_result

        if result and result.pose_landmarks:
            h, w = frame.shape[:2]
            landmarks = result.pose_landmarks[0]

            connections = [
                (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
                (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
                (25, 27), (26, 28)
            ]
            for a, b in connections:
                ax = int(landmarks[a].x * w)
                ay = int(landmarks[a].y * h)
                bx = int(landmarks[b].x * w)
                by = int(landmarks[b].y * h)
                cv2.line(frame, (ax, ay), (bx, by), (0, 255, 0), 2)

            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 200, 255), -1)

        cv2.imshow('AI體育股長開始帶操!!', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

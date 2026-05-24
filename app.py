import cv2
import mediapipe as mp
import os
import urllib.request
import threading
import numpy as np
from flask import Flask, Response, render_template_string, jsonify, request


def calc_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba)
                                  * np.linalg.norm(bc) + 1e-6)
    return round(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def get_coords(landmarks, idx, w, h):
    lm = landmarks[idx]
    return (lm.x * w, lm.y * h)


model_path = 'pose_landmarker.task'
if not os.path.exists(model_path):
    print('下載模型中...')
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
        model_path
    )
    print('下載完成')

latest_result = None
lock = threading.Lock()
current_status = {'msg': '準備開始', 'level': 'ok', 'action_idx': 0}


def on_result(result, output_image, timestamp_ms):
    global latest_result
    with lock:
        latest_result = result


options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
    running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
    result_callback=on_result
)

app = Flask(__name__)

HTML = '''
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>AI帶操教練</title>
  <style>
    body { background: #111; display: flex; flex-direction: column; justify-content: center; align-items: center; height: 100vh; margin: 0; font-family: sans-serif; }
    h1 { color: white; margin-bottom: 12px; }
    .screen { position: relative; width: 640px; }
    .screen img { width: 100%; border-radius: 12px; display: block; }
    .overlay { position: absolute; top: 16px; left: 16px; right: 16px; display: flex; justify-content: space-between; align-items: flex-start; pointer-events: none; }
    .msg { font-size: 24px; font-weight: bold; padding: 8px 16px; border-radius: 8px; background: rgba(0,0,0,0.5); }
    .msg.good { color: #4ade80; }
    .msg.ok   { color: #facc15; }
    .msg.bad  { color: #f87171; }
    .beat { font-size: 48px; color: white; background: rgba(0,0,0,0.5); padding: 8px 16px; border-radius: 8px; min-width: 60px; text-align: center; }
    .action-name { position: absolute; bottom: 16px; left: 50%; transform: translateX(-50%); font-size: 20px; color: white; background: rgba(0,0,0,0.6); padding: 6px 20px; border-radius: 8px; white-space: nowrap; }
  </style>
</head>
<body>
  <h1>AI 帶操教練</h1>
  <div class="screen">
    <img src="/video" id="feed">
    <div class="overlay">
      <div class="msg" id="msg">準備開始</div>
      <div class="beat" id="beat">1</div>
    </div>
    <div class="action-name" id="action-name">雙手上舉</div>
  </div>
  <script>
    const actions = ['雙手上舉', '側身伸展', '左右脖子拉伸', '左右弓箭步'];
    let beat = 1, actionIdx = 0, beatCount = 0;
    const BEATS_PER_ACTION = 32;
    let lastMsg = '';

    // 節拍聲
    const audioCtx = new AudioContext();
    function playBeep(freq = 880, duration = 0.08) {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.3, audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration);
      osc.start();
      osc.stop(audioCtx.currentTime + duration);
    }

    // 語音提示
    function speak(text) {
      if (!text || text === lastMsg) return;
      lastMsg = text;
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = 'zh-TW';
      u.rate = 1.1;
      window.speechSynthesis.speak(u);
    }

    function tick() {
      // 每拍都響一聲，第一拍響高音
      playBeep(beat === 1 ? 1200 : 880);
      document.getElementById('beat').textContent = beat;
      document.getElementById('action-name').textContent = actions[actionIdx];
      beat = beat === 8 ? 1 : beat + 1;
      beatCount++;
      if (beatCount >= BEATS_PER_ACTION) {
        beatCount = 0;
        actionIdx = (actionIdx + 1) % actions.length;
        fetch('/set_action?idx=' + actionIdx);
        speak(actions[actionIdx]);
      }
    }

    // 第一次點擊才啟動（瀏覽器安全限制）
    document.body.addEventListener('click', () => {
      audioCtx.resume();
      speak(actions[actionIdx]);
    }, { once: true });

    setInterval(tick, 600);

    setInterval(() => {
      fetch('/status')
        .then(r => r.json())
        .then(data => {
          const el = document.getElementById('msg');
          el.textContent = data.msg;
          el.className = 'msg ' + data.level;
          // 動作做錯時語音提示（每5秒說一次）
          if (data.level === 'bad') speak(data.msg);
        });
    }, 5000);

    setInterval(tick, 600);

    setInterval(() => {
      fetch('/status')
        .then(r => r.json())
        .then(data => {
          const el = document.getElementById('msg');
          el.textContent = data.msg;
          el.className = 'msg ' + data.level;
        });
    }, 200);
  </script>
<body>
  <p style="color:#888; font-size:13px; margin-bottom:4px;">點擊畫面啟動聲音</p>
  <h1>AI 帶操教練</h1>
</html>
'''

CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
    (25, 27), (26, 28)
]


def generate():
    cap = cv2.VideoCapture(0)
    timestamp = 0
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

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

                for a, b in CONNECTIONS:
                    ax, ay = int(landmarks[a].x*w), int(landmarks[a].y*h)
                    bx, by = int(landmarks[b].x*w), int(landmarks[b].y*h)
                    cv2.line(frame, (ax, ay), (bx, by), (0, 255, 0), 2)

                for lm in landmarks:
                    cx, cy = int(lm.x*w), int(lm.y*h)
                    cv2.circle(frame, (cx, cy), 5, (0, 200, 255), -1)

                r_angle = calc_angle(
                    get_coords(landmarks, 12, w, h),
                    get_coords(landmarks, 14, w, h),
                    get_coords(landmarks, 16, w, h)
                )
                l_angle = calc_angle(
                    get_coords(landmarks, 11, w, h),
                    get_coords(landmarks, 13, w, h),
                    get_coords(landmarks, 15, w, h)
                )

                r_wrist_y = landmarks[16].y
                r_shoulder_y = landmarks[12].y
                l_wrist_y = landmarks[15].y
                l_shoulder_y = landmarks[11].y

                r_hip = get_coords(landmarks, 24, w, h)
                l_hip = get_coords(landmarks, 23, w, h)
                r_shoulder = get_coords(landmarks, 12, w, h)
                l_shoulder = get_coords(landmarks, 11, w, h)
                r_ear = get_coords(landmarks, 8,  w, h)
                l_ear = get_coords(landmarks, 7,  w, h)
                r_knee = get_coords(landmarks, 26, w, h)
                l_knee = get_coords(landmarks, 25, w, h)
                r_ankle = get_coords(landmarks, 28, w, h)
                l_ankle = get_coords(landmarks, 27, w, h)

                shoulder_mid = (
                    (r_shoulder[0]+l_shoulder[0])/2, (r_shoulder[1]+l_shoulder[1])/2)
                hip_mid = ((r_hip[0]+l_hip[0])/2, (r_hip[1]+l_hip[1])/2)
                trunk_angle = calc_angle(
                    (shoulder_mid[0], shoulder_mid[1]-100),
                    shoulder_mid,
                    hip_mid
                )

                neck_tilt = abs(r_ear[1] - l_ear[1]) / h
                r_knee_angle = calc_angle(r_hip, r_knee, r_ankle)
                l_knee_angle = calc_angle(l_hip, l_knee, l_ankle)
                feet_spread = abs(r_ankle[0] - l_ankle[0]) / w

                r_raised = r_wrist_y < r_shoulder_y and r_angle > 150
                l_raised = l_wrist_y < l_shoulder_y and l_angle > 150

                idx = current_status.get('action_idx', 0)

                if idx == 0:  # 雙手上舉
                    if r_raised and l_raised:
                        current_status['msg'] = '雙手舉高！很棒！'
                        current_status['level'] = 'good'
                    elif r_raised or l_raised:
                        current_status['msg'] = '再把另一隻手舉高！'
                        current_status['level'] = 'ok'
                    else:
                        current_status['msg'] = '把雙手舉高！'
                        current_status['level'] = 'bad'

                elif idx == 1:  # 側身伸展
                    if trunk_angle > 20:
                        current_status['msg'] = '很好！身體繼續側彎！'
                        current_status['level'] = 'good'
                    elif trunk_angle > 10:
                        current_status['msg'] = '再多側彎一點！'
                        current_status['level'] = 'ok'
                    else:
                        current_status['msg'] = '身體往左或右側彎！'
                        current_status['level'] = 'bad'

                elif idx == 2:  # 左右脖子拉伸
                    if neck_tilt > 0.05:
                        current_status['msg'] = '很好！脖子繼續傾！'
                        current_status['level'] = 'good'
                    elif neck_tilt > 0.02:
                        current_status['msg'] = '再把脖子傾多一點！'
                        current_status['level'] = 'ok'
                    else:
                        current_status['msg'] = '把頭往左或右傾！'
                        current_status['level'] = 'bad'

                elif idx == 3:  # 左右弓箭步
                    if feet_spread > 0.3 and (r_knee_angle < 120 or l_knee_angle < 120):
                        current_status['msg'] = '弓箭步到位！很棒！'
                        current_status['level'] = 'good'
                    elif feet_spread > 0.2:
                        current_status['msg'] = '腳再跨大一點、膝蓋彎曲！'
                        current_status['level'] = 'ok'
                    else:
                        current_status['msg'] = '腳往左或右大步跨出去！'
                        current_status['level'] = 'bad'

            _, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    cap.release()


@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/status')
def status():
    return jsonify(current_status)


@app.route('/set_action')
def set_action():
    idx = int(request.args.get('idx', 0))
    current_status['action_idx'] = idx
    return jsonify({'ok': True})


@app.route('/video')
def video():
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    print('開啟瀏覽器：http://localhost:5001')
    app.run(host='0.0.0.0', port=5001, threaded=True)

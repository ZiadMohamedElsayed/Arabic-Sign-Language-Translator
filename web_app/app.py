import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import pickle
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from flask import Flask, Response, render_template_string


# ── Model ─────────────────────────────────────────────────────
class SignClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ── Load label map + model ────────────────────────────────────
with open("label_encoder.pkl", "rb") as f:
    label_map = pickle.load(f)

device = torch.device("cpu")
model = SignClassifier(63, len(label_map)).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

# ── MediaPipe ─────────────────────────────────────────────────
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector = vision.HandLandmarker.create_from_options(options)

# ── State ─────────────────────────────────────────────────────
STABLE_FRAMES = 20
COOLDOWN_FRAMES = 15

prediction_buffer = deque(maxlen=STABLE_FRAMES)
cooldown_counter = 0
current_word = []
last_committed = None

app = Flask(__name__)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

HTML = """
<html>
<head>
<meta charset="UTF-8">
<style>
  body { margin:0; background:#000; font-family: Arial; }
  img { width:100%; max-width:640px; display:block; }
  #word { color: white; font-size: 2.5em; text-align: center; padding: 10px;
          background:#111; min-height:60px; direction: rtl; }
  #hint { color: #888; font-size: 0.9em; text-align: center; padding: 5px; }
  #clear { display:block; margin:8px auto; padding:8px 24px;
           background:#c0392b; color:white; border:none;
           border-radius:6px; font-size:1em; cursor:pointer; }
</style>
</head>
<body>
<div id="word">...</div>
<div id="hint">امسك الإشارة ثابتة لإضافة حرف. غيّر شكل يدك للحرف التالي.</div>
<button id="clear" onclick="fetch('/clear')">مسح</button>
<img src="/video">
<script>
  setInterval(() => {
    fetch('/word').then(r => r.text()).then(w => {
      document.getElementById('word').innerText = w || '...';
    });
  }, 200);
</script>
</body>
</html>
"""


def normalize_landmarks(landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    coords -= coords[0]
    scale = np.linalg.norm(coords[9])
    if scale > 0:
        coords /= scale
    return coords.flatten().tolist()


def predict(landmarks):
    coords = normalize_landmarks(landmarks)
    x = torch.tensor([coords], dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        conf, idx = probs.max(dim=1)
    return label_map[idx.item()], conf.item()


def generate():
    global cooldown_counter, current_word, last_committed

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_image)

        h, w, _ = frame.shape

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]

            for lm in hand:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

            label, conf = predict(hand)
            prediction_buffer.append(label)

            if cooldown_counter > 0:
                cooldown_counter -= 1
                status = "..."
                color = (0, 165, 255)
            elif (
                len(prediction_buffer) == STABLE_FRAMES
                and len(set(prediction_buffer)) == 1
                and conf > 0.8
            ):
                if label != last_committed:
                    current_word.append(label)
                    last_committed = label
                    cooldown_counter = COOLDOWN_FRAMES
                    prediction_buffer.clear()
                status = f"✓ {label}"
                color = (0, 255, 0)
            else:
                status = f"{label} ({conf * 100:.0f}%)"
                color = (255, 255, 255)

            cv2.putText(
                frame, status, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3
            )

            filled = int((len(prediction_buffer) / STABLE_FRAMES) * w)
            cv2.rectangle(frame, (0, h - 10), (filled, h), (0, 255, 0), -1)

        else:
            prediction_buffer.clear()
            last_committed = None
            cv2.putText(
                frame,
                "No hand detected",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )

        _, buf = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/video")
def video():
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/word")
def word():
    return "".join(current_word)


@app.route("/clear")
def clear():
    global current_word, last_committed
    current_word = []
    last_committed = None
    return "ok"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050)

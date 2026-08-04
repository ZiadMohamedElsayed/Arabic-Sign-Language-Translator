# Arabic Sign Language (ArSL) Real-Time Translator 🖐️📖

![release](https://img.shields.io/badge/release-v0.1.0-blue) ![platform](https://img.shields.io/badge/platform-Android%20%7C%20Python-lightgrey)

A real-time Arabic Sign Language alphabet recognition system that uses computer vision and deep learning to translate hand gestures into text — available both as a Python/Flask prototype and as a **native Android app** running fully on-device.

## 🚀 Overview
This project extracts 21 3D hand landmarks using **MediaPipe** and classifies them into Arabic letters using a **PyTorch** Neural Network. It ships two interfaces:

*   **Web prototype** — a Flask app for quick desktop testing over a webcam.
*   **Android app (ArSL Translator)** — a native Kotlin app that runs the full pipeline (hand tracking + classification) **on-device**, with no server or internet connection required.

### Key Features
*   **Landmark-Based:** Lightweight and fast (uses coordinate data instead of raw pixels for classification).
*   **Robust Logic:** Includes stability detection (requires a gesture to be held for $N$ frames) and cooldown periods to prevent duplicate letters.
*   **Data Augmentation:** Trained on a dataset including mirrored versions of gestures to support both right and left-handed users.
*   **Fully On-Device (Android):** Hand tracking and classification both run locally via MediaPipe Tasks and LiteRT — no cloud inference, works offline.
*   **Live Debug View (Android):** Optional overlay showing the tracked hand skeleton, top-3 predictions, and per-stage inference latency, toggleable with a single tap.

---

## 🛠️ Tech Stack

**Shared / Model training**
*   **Mediapipe:** Hand landmarker tracking.
*   **PyTorch:** Deep Learning framework used to train the classifier.

**Web prototype**
*   **Flask:** Web server for the real-time UI.
*   **OpenCV:** Video stream processing.

**Android app**
*   **Kotlin** + **CameraX:** Native camera capture pipeline.
*   **MediaPipe Tasks (HandLandmarker):** On-device hand landmark detection.
*   **LiteRT (TensorFlow Lite):** Runs the converted classifier (`.tflite`) directly on-device.

---

## 📁 Project Structure
```
.
├── app.py                     # Flask prototype: main app + inference logic
├── best_model.pth             # Trained PyTorch model weights
├── label_encoder.pkl          # Mapping of numerical IDs to Arabic characters
├── hand_landmarker.task       # MediaPipe pre-trained landmarker bundle
├── notebooks/
│   ├── landmark_extraction.ipynb   # Extracts + normalizes landmarks from image datasets
│   └── model_training.ipynb        # Trains the PyTorch MLP classifier
└── android_app/                # Native Android app (Kotlin)
    └── app/src/main/
        ├── java/com/ziadmohamed/arsltranslator/
        │   ├── MainActivity.kt          # Camera pipeline, inference, word-building logic
        │   └── HandOverlayView.kt       # Custom view drawing the live hand skeleton
        ├── res/layout/activity_main.xml # UI: camera preview, word bar, debug panel
        └── assets/
            ├── hand_landmarker.task     # Same MediaPipe bundle used by the Flask app
            └── hand_classifier.tflite   # best_model.pth converted to LiteRT format
```

---

## ⚙️ Installation & Usage

### Web prototype

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/your-username/arabic-sign-language-translator.git
    cd arabic-sign-language-translator
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the app**:
    ```bash
    python app.py
    ```

4.  Open your browser to `http://localhost:5050`.

### Android app

**Option A — Install the prebuilt APK (easiest):**

1.  Download `app-release.apk` from the [latest release](../../releases/latest).
2.  On your Android device, allow installs from unknown sources if prompted (Settings → Security → Install unknown apps → select your browser/file manager).
3.  Open the downloaded APK to install.
4.  Grant camera permission when the app first launches — that's it, everything runs on-device with no internet connection needed.

> **Note:** this is an early release (`v0.1.0`) — hand tracking and letter classification work end-to-end, but expect rough edges. See the [roadmap](#-future-roadmap) below for what's planned next.

**Option B — Build from source:**

1.  Open the `android_app/` folder in **Android Studio**.
2.  Let Gradle sync and download dependencies.
3.  Connect an Android device (or use an emulator) with a camera.
4.  Hit **Run** — the app builds and installs directly, no separate model download or server needed since everything ships in `assets/`.

**Converting your own model for Android:** if you retrain `best_model.pth`, convert it to `.tflite` before dropping it into `assets/`:
```bash
pip install litert-torch --break-system-packages
```
```python
import torch
edge_model = litert_torch.convert(model, (torch.randn(1, 63),))
edge_model.export("hand_classifier.tflite")
```

---

## 🧠 Model Architecture
The classifier is a Multi-Layer Perceptron (MLP) designed for low-latency performance:
*   **Input Layer**: 63 features (21 landmarks × 3 coordinates $[x, y, z]$), wrist-centered and scale-normalized before being fed to the model.
*   **Hidden Layers**: 256, 128, and 64 neurons with **Batch Normalization** and **Dropout** (0.3) for regularization.
*   **Output Layer**: 31 logits (one per Arabic alphabet class), passed through softmax at inference time.

---

## 🚧 Future Roadmap
- [ ] **Word Recognition**: Move from static letter classification to dynamic gesture recognition (LSTMs/Transformers).
- [x] **Mobile App**: Native Android app for on-device ArSL-to-Text translation, built with Kotlin, MediaPipe Tasks, and LiteRT.
- [ ] **NLP Integration**: Add an Arabic dictionary to auto-correct spelled words.
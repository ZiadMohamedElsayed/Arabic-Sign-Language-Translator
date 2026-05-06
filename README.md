# Arabic Sign Language (ArSL) Real-Time Translator 🖐️📖

A real-time Arabic Sign Language alphabet recognition system that uses computer vision and deep learning to translate hand gestures into text.

## 🚀 Overview
This project extracts 21 3D hand landmarks using **MediaPipe** and classifies them into Arabic letters using a **PyTorch** Neural Network. It features a web interface built with **Flask** that allows for continuous spelling of words.

### Key Features
*   **Landmark-Based:** Lightweight and fast (uses coordinate data instead of raw pixels for classification).
*   **Robust Logic:** Includes stability detection (requires a gesture to be held for $N$ frames) and cooldown periods to prevent duplicate letters.
*   **Data Augmentation:** Trained on a dataset including mirrored versions of gestures to support both right and left-handed users.

---

## 🛠️ Tech Stack
*   **Mediapipe:** Hand landmarker tracking.
*   **PyTorch:** Deep Learning framework for the classifier.
*   **Flask:** Web server for the real-time UI.
*   **OpenCV:** Video stream processing.

---

## 📁 Project Structure
*   `app.py`: The main Flask application and inference logic.
*   `best_model.pth`: Trained PyTorch model weights.
*   `label_encoder.pkl`: Mapping of numerical IDs to Arabic characters.
*   `hand_landmarker.task`: MediaPipe pre-trained landmarker bundle.
*   `notebooks/`: Contains the original Kaggle notebooks for landmark extraction and training.

---

## ⚙️ Installation & Usage

1.  **Clone the repository**:
    ```bash
    git clone [https://github.com/your-username/arabic-sign-language-translator.git](https://github.com/your-username/arabic-sign-language-translator.git)
    cd arabic-sign-language-translator
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the App**:
    ```bash
    python app.py
    ```
4.  Open your browser to `http://localhost:5050`.
---

## 🧠 Model Architecture
The classifier is a Multi-Layer Perceptron (MLP) designed for low-latency performance:
*   **Input Layer**: 63 features (21 landmarks × 3 coordinates $[x, y, z]$)
*   **Hidden Layers**: 256, 128, and 64 neurons with **Batch Normalization** and **Dropout** (0.3) for regularization.
*   **Output Layer**: Softmax activation corresponding to the number of Arabic alphabet classes.

---

## 🚧 Future Roadmap
- [ ] **Word Recognition**: Move from static letter classification to dynamic gesture recognition (LSTMs/Transformers).
- [ ] **Mobile App**: Developing a Flutter-based application for ArSL-to-Speech and ArSL-to-Text translation.
- [ ] **NLP Integration**: Add an Arabic dictionary to auto-correct spelled words.
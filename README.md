# Hand Gesture Recognition

A real-time hand gesture recognition system built using MediaPipe and a custom trained Machine Learning model.

---

## 📌 Overview

This project detects hand gestures from a webcam feed and classifies them using a trained model.

It combines:

- **MediaPipe** → hand landmark detection
- **scikit-learn** → gesture classification
- **OpenCV** → real-time video processing

---

## 🚀 Features

- Real-time hand tracking using webcam
- Custom gesture training
- Machine learning-based classification
- Smoothed predictions for stability
- Visual bounding box + gesture label

---

## 🧠 How It Works

1. MediaPipe detects 21 hand landmarks
2. Landmarks are converted into normalized coordinates
3. Data is fed into a trained RandomForest model
4. The model predicts the gesture
5. Predictions are smoothed using a history buffer

---

## 🛠️ Tech Stack

- Python
- OpenCV
- MediaPipe
- scikit-learn
- pandas
- joblib

---

## 📂 Project Structure

```bash
mediapipe_hand_tracker/
├── main.py
├── train_model.py
├── collect_data.py
├── gestures.csv
├── gesture_model.pkl
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/ShaliaRamiah/handGestureRecognition.git
cd mediapipe_hand_tracker
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install required packages

```bash
pip install opencv-python mediapipe pandas scikit-learn joblib
```

### 4. (Recommended) Install exact versions

```bash
pip install -r requirements.txt
```

> ⚠️ **Installation Note**
> During development, dependency installation required troubleshooting due to environment-specific issues (such as package builds and version conflicts).
> A stable setup was achieved by defining all dependencies explicitly in `requirements.txt` and installing via:
>
> ```bash
> pip install -r requirements.txt
> ```
>
> If you encounter installation issues, it is recommended to use the `requirements.txt` file instead of installing packages individually.

---

## 📊 Step 1: Collect Gesture Data

```bash
python collect_data.py
```

**Instructions:**

- Show your hand gesture to the camera
- Press `S` to save samples
- Press `ESC` to exit
- Change the label in the script to collect different gestures

---

## 🤖 Step 2: Train the Model

```bash
python train_model.py
```

This will:

- Train a model using `gestures.csv`
- Save the trained model as `gesture_model.pkl`

---

## 🎥 Step 3: Run the Gesture Detector

```bash
python main.py
```

This will:

- Open your webcam
- Detect hand gestures in real-time
- Display predicted gesture on screen

---

## 📚 Resources

- [MediaPipe Hands Documentation](https://mediapipe.readthedocs.io/en/latest/solutions/hands.html)
- [MediaPipe Python Setup Guide](https://mediapipe.readthedocs.io/en/latest/getting_started/python.html)

---

## 🙌 Acknowledgements

- [Google MediaPipe](https://github.com/google/mediapipe)
- [scikit-learn](https://scikit-learn.org/)


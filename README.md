# Real-Time Hand Detection & Sign Language Gesture Recognition

This project implements a real-time sign language gesture recognition pipeline using **OpenCV**, **MediaPipe Hands**, and **Scikit-Learn (RandomForestClassifier)**.

---

## 📌 Project Overview

- **`images.py`**: Webcam data collection utility for capturing sign language gesture datasets.
- **`preproc.py`**: Extracts normalized 2D hand landmark coordinates $(x, y)$ using MediaPipe and trains a Random Forest classification model saved as `model.p`.
- **`result.py`**: Real-time sign gesture recognition using your webcam feed, displaying hand landmarks, bounding boxes, predictions, and exporting output sentences to `OutputFile.csv`.

---

## 🛠️ Environment Setup

### Option 1: Python `venv` (Recommended)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/soufine-elhaddad/HandDetection.git
   cd HandDetection
   ```

2. **Create and activate virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

### Option 2: Conda Environment

If you run with Conda (e.g., Anaconda environment named `test`):
```bash
conda activate test
pip install -r requirements.txt
```

---

## 🚀 How to Run

### 1. Collect Custom Dataset (Optional)
To capture hand images for gesture classes using your webcam:
```bash
python images.py
```

### 2. Extract Landmarks & Train Model
Train the Random Forest classifier on images inside `./data`:
```bash
python preproc.py
```
This generates the trained model file `model.p`.

### 3. Run Real-Time Gesture Inference
Launch real-time gesture recognition:
```bash
python result.py
```
- Press **ESC** to exit the camera feed.
- Recognized words/letters are automatically saved to `OutputFile.csv`.

---

## 📁 Repository Structure

```
HandDetection/
├── data/                                 # Gesture dataset directory
├── images.py                             # Webcam dataset collector
├── preproc.py                            # Landmark extractor & model trainer
├── result.py                             # Real-time gesture detector
├── model.p                               # Trained Machine Learning Model
├── requirements.txt                      # Python dependencies
├── .gitignore                            # Git ignore rules
└── README.md                             # Documentation
```

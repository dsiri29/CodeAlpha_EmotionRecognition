# 🌅 EmotiWave — Speech Emotion Recognition
**CodeAlpha Machine Learning Internship — Task 2**

Recognizes human emotion (happy, sad, angry, calm, fearful, disgust, surprised, neutral)
from a short speech audio clip, using MFCC features and a CNN + LSTM model.

---

## 📁 Folder Structure
```
CodeAlpha_EmotionRecognition/
├── data/
│   └── README.md              # dataset download instructions
├── models/                    # trained model saved here
├── src/
│   ├── feature_extraction.py
│   ├── train_model.py
│   └── predict.py
├── app.py                     # Streamlit UI (sunrise/warm theme)
├── requirements.txt
└── README.md
```

## ✅ Step-by-Step: How to Run

### 1. Install dependencies
```bash
cd CodeAlpha_EmotionRecognition
pip install -r requirements.txt
```

### 2. Get the dataset (REQUIRED — must be downloaded manually)
Follow `data/README.md`:
- Download from Kaggle: https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio
- Unzip it
- Place the `Actor_01` ... `Actor_24` folders inside `data/RAVDESS/`

### 3. Train the model
```bash
python src/train_model.py --data_dir data/RAVDESS --epochs 60
```
Saves `models/emotion_model.h5` and `models/label_classes.npy`.
Takes roughly 15–40 minutes on a normal CPU.

### 4. Launch the app
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`.

### 5. Use it
- Upload a `.wav` clip
- Click "☀️ Reveal the Emotion"
- See the emoji result, a radial confidence gauge, and a ranked list of all emotions

## 🚀 For your CodeAlpha submission
- Push this folder to GitHub as `CodeAlpha_EmotionRecognition`
- Record a demo video, post on LinkedIn tagging @CodeAlpha

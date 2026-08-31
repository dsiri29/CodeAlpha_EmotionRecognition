"""
predict.py
-----------
Loads the trained model and predicts the emotion of a single audio file.
"""

import os
import sys

import numpy as np
from tensorflow.keras.models import load_model

sys.path.append(os.path.dirname(__file__))
from feature_extraction import extract_features

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "emotion_model.h5")
CLASSES_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "label_classes.npy")

EMOTION_EMOJIS = {
    "neutral": "😐", "calm": "😌", "happy": "😄", "sad": "😢",
    "angry": "😠", "fearful": "😨", "disgust": "🤢", "surprised": "😲",
}

EMOTION_COLORS = {
    "neutral": "#9e9e9e", "calm": "#64b5f6", "happy": "#ffca28", "sad": "#5c6bc0",
    "angry": "#ef5350", "fearful": "#8e24aa", "disgust": "#66bb6a", "surprised": "#ff7043",
}


def load_trained_model():
    model = load_model(MODEL_PATH)
    classes = np.load(CLASSES_PATH, allow_pickle=True)
    return model, classes


def predict_emotion(file_path, model=None, classes=None):
    if model is None or classes is None:
        model, classes = load_trained_model()

    mfcc = extract_features(file_path)
    if mfcc is None:
        return None

    mfcc = np.transpose(mfcc, (1, 0))
    mfcc = np.expand_dims(mfcc, axis=0)

    probs = model.predict(mfcc, verbose=0)[0]
    predicted_idx = np.argmax(probs)
    predicted_label = classes[predicted_idx]

    return {
        "label": predicted_label,
        "emoji": EMOTION_EMOJIS.get(predicted_label, "🎤"),
        "color": EMOTION_COLORS.get(predicted_label, "#26a69a"),
        "confidence": float(probs[predicted_idx]),
        "all_probs": {cls: float(p) for cls, p in zip(classes, probs)},
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <audio_file.wav>")
        sys.exit(1)
    result = predict_emotion(sys.argv[1])
    print(f"Predicted emotion: {result['label']} {result['emoji']} ({result['confidence']*100:.1f}%)")

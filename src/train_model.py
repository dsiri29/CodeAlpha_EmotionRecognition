"""
train_model.py
---------------
Trains a CNN + LSTM model to classify emotion from speech audio.

Usage:
    python src/train_model.py --data_dir data/RAVDESS
"""

import argparse
import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

sys.path.append(os.path.dirname(__file__))
from feature_extraction import extract_features, emotion_from_ravdess_filename


def load_dataset(data_dir):
    features, labels = [], []
    wav_files = []

    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.endswith(".wav"):
                wav_files.append(os.path.join(root, f))

    if not wav_files:
        raise FileNotFoundError(
            f"No .wav files found in '{data_dir}'. Download RAVDESS and place it there (see data/README.md)."
        )

    print(f"Found {len(wav_files)} audio files. Extracting MFCC features...")

    for i, path in enumerate(wav_files):
        mfcc = extract_features(path)
        if mfcc is not None:
            features.append(mfcc)
            labels.append(emotion_from_ravdess_filename(os.path.basename(path)))
        if (i + 1) % 100 == 0:
            print(f"  processed {i + 1}/{len(wav_files)}")

    return np.array(features), np.array(labels)


def build_model(input_shape, num_classes):
    model = Sequential([
        Conv1D(128, kernel_size=5, activation="relu", input_shape=input_shape),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        Conv1D(64, kernel_size=5, activation="relu"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        LSTM(128, return_sequences=False),
        Dropout(0.3),

        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/RAVDESS")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    X, y = load_dataset(args.data_dir)
    X = np.transpose(X, (0, 2, 1))

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    y_categorical = to_categorical(y_encoded)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42, stratify=y_categorical
    )

    print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
    print(f"Classes: {list(encoder.classes_)}")

    model = build_model(input_shape=(X.shape[1], X.shape[2]), num_classes=y_categorical.shape[1])
    model.summary()

    os.makedirs("models", exist_ok=True)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ModelCheckpoint("models/emotion_model.h5", save_best_only=True, monitor="val_accuracy"),
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%")

    np.save("models/label_classes.npy", encoder.classes_)
    print("Model saved to models/emotion_model.h5")
    print("Label classes saved to models/label_classes.npy")


if __name__ == "__main__":
    main()

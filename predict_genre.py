import librosa
import numpy as np
import joblib

# Load trained model, scaler, and encoder
model = joblib.load("genre_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")

def extract_features(file):
    """Extracts MFCC, Chroma, Spectral Centroid, ZCR from a single audio file."""
    y, sr = librosa.load(file, duration=30)
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)
    spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr).T, axis=0)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y).T, axis=0)
    return np.hstack([mfcc, chroma, spec_centroid, zcr])

# 🔍 Path to the new audio file
file_path = input("Enter path to audio file (.wav): ")

# Extract features
features = extract_features(file_path)
features = scaler.transform([features])  # Scale the features

# Predict genre
prediction = model.predict(features)[0]
genre = encoder.inverse_transform([prediction])[0]

print(f"Predicted Genre: {genre}")

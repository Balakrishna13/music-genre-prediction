import os
import librosa
import numpy as np
import pandas as pd

"""Create a file extract_features.py"""
"""This extracts MFCCs, Chroma, Spectral Centroid, and  Zero Crossing Rate"""                                       


def extract_features(file):
    """Extracts multiple audio features and returns them as a NumPy array"""
    y, sr = librosa.load(file, duration=30)
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)
    spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr).T, axis=0)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y).T, axis=0)
    return np.hstack([mfcc, chroma, spec_centroid, zcr])

genres = ['classical', 'pop', 'rock', 'jazz', 'hiphop']

data = []
for g in genres:
    folder = f"data/{g}"
    if not os.path.exists(folder):
        print(f"⚠️ Folder not found: {folder}")
        continue
    for filename in os.listdir(folder):
        if filename.endswith('.wav'):
            filepath = os.path.join(folder, filename)
            try:
                features = extract_features(os.path.join(folder, filename))
                data.append(np.hstack([features, g]))
            except Exception as e:
                print(f"Error processing {filename} in {folder}: {e}")

columns = [f"mfcc_{i}" for i in range(1, 14)] + \
           [f"chroma_{i}" for i in range(1, 13)] + \
           ["spectral_centroid", "zero_cross_rate", "label"]

df = pd.DataFrame(data, columns=columns)
df.to_csv('features.csv', index=False)
print("Features extracted and saved to features.csv")

import os
import numpy as np
import librosa
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

def extract_features(file_path, sr=22050, n_mfcc=40, n_mels=128, duration=3.0):
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration, mono=True)
        target_len = int(sr * duration)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))

        features = []

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        features.extend(np.mean(mfcc, axis=1))
        features.extend(np.std(mfcc, axis=1))

        mfcc_delta = librosa.feature.delta(mfcc)
        features.extend(np.mean(mfcc_delta, axis=1))
        features.extend(np.std(mfcc_delta, axis=1))

        stft = np.abs(librosa.stft(y))
        chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
        features.extend(np.mean(chroma, axis=1))
        features.extend(np.std(chroma, axis=1))

        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
        features.extend(np.mean(mel, axis=1))
        features.extend(np.std(mel, axis=1))

        zcr = librosa.feature.zero_crossing_rate(y)
        features.append(np.mean(zcr))
        features.append(np.std(zcr))

        rms = librosa.feature.rms(y=y)
        features.append(np.mean(rms))
        features.append(np.std(rms))

        contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
        features.extend(np.mean(contrast, axis=1))
        features.extend(np.std(contrast, axis=1))

        return np.array(features, dtype=np.float32)

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def get_label(filename):
    parts = os.path.basename(filename).split('-')
    return EMOTION_MAP.get(parts[2], None)

def load_dataset(data_dir):
    X, y = [], []
    wav_files = []

    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if f.endswith('.wav'):
                wav_files.append(os.path.join(root, f))

    print(f"Found {len(wav_files)} audio files")

    for fpath in tqdm(wav_files, desc="Extracting features"):
        label = get_label(fpath)
        if label is None:
            continue
        feats = extract_features(fpath)
        if feats is not None:
            X.append(feats)
            y.append(label)

    X = np.array(X)
    y = np.array(y)
    print(f"Done. Shape: X={X.shape}, y={y.shape}")
    print(f"Emotions: {pd.Series(y).value_counts()}")
    return X, y

if __name__ == '__main__':
    X, y = load_dataset('./data')
    np.save('X_features.npy', X)
    np.save('y_labels.npy', y)
    print("Saved X_features.npy and y_labels.npy")
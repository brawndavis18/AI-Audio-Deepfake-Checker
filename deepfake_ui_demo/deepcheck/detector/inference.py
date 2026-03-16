
import os
import numpy as np
import librosa
import soundfile as sf
import tempfile
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

try:
    from moviepy.editor import VideoFileClip
except Exception:
    VideoFileClip = None

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')

def extract_audio_if_needed(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in ['.wav', '.mp3', '.flac', '.ogg', '.m4a']:
        return path, False
    # Treat as video
    if VideoFileClip is None:
        raise RuntimeError('moviepy is required to process video files.')
    clip = VideoFileClip(path)
    tmp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    clip.audio.write_audiofile(tmp_wav.name, verbose=False, logger=None)
    clip.close()
    return tmp_wav.name, True

def featurize(audio_path, sr_target=16000):
    y, sr = librosa.load(audio_path, sr=sr_target, mono=True)
    # Basic robust features (works without training just to demo UI)
    #  - MFCCs mean/std
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_stats = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    #  - Spectral centroid & rolloff
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr).mean()
    zcr = librosa.feature.zero_crossing_rate(y).mean()
    feats = np.concatenate([mfcc_stats, [centroid, rolloff, zcr]]).astype(np.float32)
    return feats

def load_or_dummy_model(n_features):
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    # Fallback: make a simple scaler + logistic regression trained on synthetic data
    rng = np.random.default_rng(0)
    X_h = rng.normal(0.0, 1.0, size=(200, n_features))
    X_ai = rng.normal(0.5, 1.2, size=(200, n_features))
    X = np.vstack([X_h, X_ai])
    y = np.array([0]*len(X_h) + [1]*len(X_ai))
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    clf = LogisticRegression(max_iter=1000).fit(Xs, y)
    return {'scaler': scaler, 'clf': clf}

def predict_proba(audio_or_video_path):
    audio_path, was_extracted = extract_audio_if_needed(audio_or_video_path)
    feats = featurize(audio_path)
    n_features = feats.shape[0]
    model = load_or_dummy_model(n_features)
    if isinstance(model, dict):
        scaler = model['scaler']
        clf = model['clf']
    else:
        # Assume a pipeline-like with scaler & clf attributes
        scaler = getattr(model, 'scaler', None)
        clf = getattr(model, 'clf', None)
        if scaler is None or clf is None:
            # Assume joblib saved a pipeline
            try:
                proba = model.predict_proba([feats])[0,1]
                return float(proba)
            except Exception:
                raise RuntimeError('Unsupported model.pkl format.')
    Xs = scaler.transform([feats])
    proba = clf.predict_proba(Xs)[0,1]
    return float(proba)

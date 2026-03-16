import os
import argparse
import glob
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# --- must match inference.py featurize() ---
def featurize(audio_path, sr_target=16000):
    y, sr = librosa.load(audio_path, sr=sr_target, mono=True)
    # (optional) short/long handling
    if y.size == 0:
        raise ValueError("Empty/invalid audio")

    # same features & order as inference.py
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_stats = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr).mean()
    zcr = librosa.feature.zero_crossing_rate(y).mean()
    feats = np.concatenate([mfcc_stats, [centroid, rolloff, zcr]]).astype(np.float32)
    return feats

def collect_files(pos_dir, neg_dir, exts=(".wav",".mp3",".flac",".ogg",".m4a",".aac",".wma",".mp2",".mpga",".m4b")):
    def all_audio(d):
        files = []
        for e in exts:
            files.extend(glob.glob(os.path.join(d, f"**/*{e}"), recursive=True))
        return files
    pos = all_audio(pos_dir)
    neg = all_audio(neg_dir)
    return pos, neg

def safe_feat(path):
    try:
        return featurize(path)
    except Exception as e:
        print(f"[WARN] Skipping {path}: {e}")
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai_dir", required=True, help="Folder with AI/generated audio")
    ap.add_argument("--human_dir", required=True, help="Folder with Human/real audio")
    ap.add_argument("--out", default=os.path.join("deepcheck","detector","model.pkl"),
                    help="Where to write the trained model.pkl")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max_files", type=int, default=0, help="Debug: cap files per class (0 = no cap)")
    args = ap.parse_args()

    ai_files, human_files = collect_files(args.ai_dir, args.human_dir)
    if args.max_files and args.max_files > 0:
        ai_files = ai_files[:args.max_files]
        human_files = human_files[:args.max_files]

    print(f"AI files: {len(ai_files)} | Human files: {len(human_files)}")

    X, y = [], []
    for f in ai_files:
        v = safe_feat(f)
        if v is not None:
            X.append(v); y.append(1)   # 1 = AI
    for f in human_files:
        v = safe_feat(f)
        if v is not None:
            X.append(v); y.append(0)   # 0 = Human

    if not X:
        raise RuntimeError("No features extracted. Check your folders and file types.")
    X = np.vstack(X).astype(np.float32)
    y = np.array(y)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=args.test_size,
                                              random_state=args.seed, stratify=y)

    scaler = StandardScaler().fit(X_tr)
    X_trs = scaler.transform(X_tr)
    X_tes = scaler.transform(X_te)

    # You can tweak C, class_weight, etc.
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed)
    clf.fit(X_trs, y_tr)

    # Eval
    y_probs = clf.predict_proba(X_tes)[:,1]
    y_pred  = (y_probs >= 0.5).astype(int)
    print("\n=== Test metrics ===")
    print(classification_report(y_te, y_pred, target_names=["Human(0)","AI(1)"]))
    try:
        auc = roc_auc_score(y_te, y_probs)
        print(f"AUC: {auc:.4f}")
    except Exception:
        pass

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    # Save in a dict your inference.py expects (scaler & clf inside)
    joblib.dump({"scaler": scaler, "clf": clf}, args.out)
    print(f"\nSaved model to: {args.out}")

if __name__ == "__main__":
    main()

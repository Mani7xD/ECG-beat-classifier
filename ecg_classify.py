"""
ECG beat classification: normal vs abnormal (MIT-BIH Arrhythmia Database)

Python port of ecg_classify.m. Same pipeline, step for step:
  load -> add noise -> Butterworth high-pass -> per-beat statistical features
  -> balance classes -> stratified 70/30 split -> one-hidden-layer neural
  network (20 tanh neurons) -> accuracy / sensitivity / specificity.

Extra (not in the MATLAB script): a stricter "inter-patient" evaluation that
tests on records the network has never seen any beat from.

Install:   pip install -r requirements.txt
Run:       python ecg_classify.py
Outputs:   everything is written to ./results/
"""

import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis, skew
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

# --------------------------------------------------------------------------
# Settings (same values as the MATLAB script)
# --------------------------------------------------------------------------
RECORDS = ["100", "101", "103", "105", "106", "119",
           "200", "203", "208", "213", "233"]
LEAD = 0                    # channel 0 = MLII (MATLAB's lead 1)
FS = 360                    # MIT-BIH sampling rate (Hz)
NOISE_LEVEL = 0.2           # std of added Gaussian noise (mV)
ORDER = 4                   # Butterworth order
CUTOFF_FREQ = 0.5           # Hz
PRE = round(0.25 * FS)      # samples before the R peak (90)
POST = round(0.40 * FS)     # samples after the R peak (144)

NORMAL_SYMS = "NLRej"       # normal, bundle branch blocks, escape
ABNORMAL_SYMS = "AaJSVEF"   # atrial/nodal/ventricular ectopic, fusion

FEAT_NAMES = ["Mean", "Median", "Std", "Min", "Max",
              "Skewness", "Kurtosis", "PreRR", "PostRR"]

SEED = 0                    # reproducible noise, split and training
OUT_DIR = "results"
LOCAL_DIR = None            # set to a folder with 100.dat/.hea/.atr to work offline
SHOW_RECORDS = [("100", "Normal ECG (record 100)"),
                ("119", "Abnormal ECG (record 119)")]
RUN_INTER_PATIENT = True    # extra, stricter evaluation
SHOW_PLOTS = False          # True = also open figures on screen (they are always saved)

# 4th-order Butterworth high-pass. Second-order sections are numerically
# safer than (b, a) for a cutoff this low (0.5 Hz at 360 Hz).
SOS = butter(ORDER, CUTOFF_FREQ, btype="highpass", fs=FS, output="sos")

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# --------------------------------------------------------------------------
# Data loading and preprocessing
# --------------------------------------------------------------------------
def load_record(rec):
    """Return (signal, beat sample indices, beat symbols) for one record."""
    if LOCAL_DIR:
        path = os.path.join(LOCAL_DIR, rec)
        r = wfdb.rdrecord(path, channels=[LEAD])
        a = wfdb.rdann(path, "atr")
    else:
        r = wfdb.rdrecord(rec, pn_dir="mitdb", channels=[LEAD])
        a = wfdb.rdann(rec, "atr", pn_dir="mitdb")
    return (r.p_signal[:, 0].astype(float),
            np.asarray(a.sample),
            np.asarray(a.symbol))


def add_noise_and_filter(sig, rng):
    """Add white Gaussian noise, then zero-phase high-pass filter."""
    noisy = sig + NOISE_LEVEL * rng.standard_normal(len(sig))
    filt = sosfiltfilt(SOS, noisy)
    return noisy, filt


def extract_beats(filt, samples, symbols):
    """One feature row and one label per beat (0 normal, 1 abnormal)."""
    keep = np.isin(symbols, list(NORMAL_SYMS + ABNORMAL_SYMS))  # drop rhythm/noise markers
    ann, typ = samples[keep], symbols[keep]
    rr = np.diff(ann) / FS                                     # RR intervals in seconds

    F, L = [], []
    for k in range(1, len(ann) - 1):                           # need a previous and next beat
        i0, i1 = ann[k] - PRE, ann[k] + POST
        if i0 < 0 or i1 >= len(filt):
            continue
        w = filt[i0:i1 + 1]
        F.append([w.mean(), np.median(w), w.std(ddof=1), w.min(), w.max(),
                  skew(w), kurtosis(w, fisher=False),          # raw kurtosis, as in MATLAB
                  rr[k - 1], rr[k]])
        L.append(int(typ[k] in ABNORMAL_SYMS))
    return np.array(F), np.array(L, dtype=int)


def build_dataset():
    """Build (or load from cache) X, Y and the record id of every beat."""
    os.makedirs(OUT_DIR, exist_ok=True)
    cache = os.path.join(OUT_DIR, "beats_cache.npz")
    meta = json.dumps([RECORDS, NOISE_LEVEL, ORDER, CUTOFF_FREQ, PRE, POST, SEED])

    if os.path.exists(cache):
        c = np.load(cache, allow_pickle=False)
        if str(c["meta"]) == meta:
            print(f"Loaded cached beats from {cache} (delete it to rebuild)")
            return c["X"], c["Y"], c["G"]

    Xs, Ys, Gs = [], [], []
    for r, rec in enumerate(RECORDS):
        print(f"Reading mitdb/{rec} ...")
        sig, samples, symbols = load_record(rec)
        rng = np.random.default_rng(SEED + r)
        _, filt = add_noise_and_filter(sig, rng)
        F, L = extract_beats(filt, samples, symbols)
        Xs.append(F); Ys.append(L); Gs.append(np.full(len(L), r))

    X, Y, G = np.vstack(Xs), np.concatenate(Ys), np.concatenate(Gs)
    np.savez(cache, X=X, Y=Y, G=G, meta=meta)
    return X, Y, G


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_examples():
    """Original / noisy / filtered traces (first 10 s) for one normal and one abnormal record."""
    for r, (rec, title) in enumerate(SHOW_RECORDS):
        sig, _, _ = load_record(rec)
        rng = np.random.default_rng(SEED + 100 + r)
        noisy, filt = add_noise_and_filter(sig, rng)
        n = slice(0, 10 * FS)
        t = np.arange(10 * FS) / FS
        fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        ax[0].plot(t, sig[n]);   ax[0].set_title(f"{title} - original")
        ax[1].plot(t, noisy[n]); ax[1].set_title("With added noise")
        ax[2].plot(t, filt[n]);  ax[2].set_title("After high-pass filter")
        for a in ax:
            a.set_ylabel("mV")
        ax[2].set_xlabel("Time (s)")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"ecg_{rec}_filtering.png"), dpi=150)
        if not SHOW_PLOTS:
            plt.close(fig)


def plot_confusion(y_true, y_pred, title, filename):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["Normal", "Abnormal"],
        normalize="true", values_format=".2f", cmap="Blues", ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, filename), dpi=150)
    if not SHOW_PLOTS:
        plt.close(fig)


# --------------------------------------------------------------------------
# Model and metrics
# --------------------------------------------------------------------------
def make_model(seed=SEED):
    """MinMax scaling to [-1, 1] (MATLAB's mapminmax) + ONE hidden layer, 20 tanh neurons."""
    return make_pipeline(
        MinMaxScaler(feature_range=(-1, 1)),
        MLPClassifier(hidden_layer_sizes=(20,), activation="tanh",
                      max_iter=300, early_stopping=True,
                      validation_fraction=0.15, n_iter_no_change=6,
                      random_state=seed))


def balance(X, Y, rng):
    """Downsample the majority class so both classes are the same size."""
    idx_n, idx_a = np.where(Y == 0)[0], np.where(Y == 1)[0]
    n_min = min(len(idx_n), len(idx_a))
    sel = np.concatenate([rng.choice(idx_n, n_min, replace=False),
                          rng.choice(idx_a, n_min, replace=False)])
    return X[sel], Y[sel], sel


def metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    return {"accuracy": 100 * (tp + tn) / (tp + tn + fp + fn),
            "sensitivity": 100 * sens, "specificity": 100 * spec,
            "precision": 100 * prec,
            "balanced_accuracy": 100 * np.nanmean([sens, spec]),
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}


def print_metrics(m, header):
    print(f"\n{header}")
    print(f"  Accuracy          : {m['accuracy']:.2f}%")
    print(f"  Sensitivity       : {m['sensitivity']:.2f}%   (abnormal beats caught)")
    print(f"  Specificity       : {m['specificity']:.2f}%   (normal beats left alone)")
    print(f"  Precision         : {m['precision']:.2f}%")
    print(f"  Balanced accuracy : {m['balanced_accuracy']:.2f}%")
    print(f"  TP={m['TP']}  FN={m['FN']}  FP={m['FP']}  TN={m['TN']}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Visualise one normal and one abnormal record
    plot_examples()

    # 2. Build the dataset: one feature row and one label per beat
    X, Y, G = build_dataset()
    print(f"\nTotal beats: {len(Y)}  (normal {np.sum(Y == 0)}, abnormal {np.sum(Y == 1)})")

    # 3. Feature table: class means
    table = pd.DataFrame({"Normal": X[Y == 0].mean(axis=0),
                          "Abnormal": X[Y == 1].mean(axis=0)}, index=FEAT_NAMES)
    print("\nFeature means by class:")
    print(table.round(4).to_string())
    table.to_csv(os.path.join(OUT_DIR, "feature_table.csv"))

    # ---------------- A. Same evaluation as the MATLAB script ----------------
    # 4. Balance classes, 5. stratified 70/30 split
    Xb, Yb, _ = balance(X, Y, rng)
    Xtr, Xte, Ytr, Yte = train_test_split(
        Xb, Yb, test_size=0.3, stratify=Yb, random_state=SEED)

    # 6. Train: ONE hidden layer, 20 neurons
    model = make_model()
    model.fit(Xtr, Ytr)

    # 7. Evaluate on the untouched test set
    Ypred = model.predict(Xte)
    mA = metrics(Yte, Ypred)
    print(f"\nTest accuracy: {mA['accuracy']:.2f}% on {len(Yte)} beats")
    print_metrics(mA, "A. Random beat-level split (balanced test set)")
    print("   Note: beats from the same patient are in both train and test, "
          "so this is optimistic.")
    plot_confusion(Yte, Ypred, f"Test accuracy {mA['accuracy']:.2f}%",
                   "confusion_random_split.png")
    joblib.dump(model, os.path.join(OUT_DIR, "model.joblib"))

    results = {"random_split": mA}

    # ---------------- B. Stricter: leave-records-out ----------------
    if RUN_INTER_PATIENT:
        print("\nB. Inter-patient evaluation (test records never seen in training) ...")
        gkf = GroupKFold(n_splits=5)
        all_true, all_pred, folds = [], [], []
        for f, (tr, te) in enumerate(gkf.split(X, Y, groups=G), start=1):
            Xt, Yt, _ = balance(X[tr], Y[tr], rng)        # balance TRAIN only
            m = make_model(SEED + f).fit(Xt, Yt)
            yp = m.predict(X[te])                         # test stays realistic/unbalanced
            all_true.append(Y[te]); all_pred.append(yp)
            fm = metrics(Y[te], yp)
            test_recs = [RECORDS[i] for i in np.unique(G[te])]
            folds.append({"test_records": test_recs, **fm})
            print(f"  fold {f}: test records {test_recs}  "
                  f"acc {fm['accuracy']:.1f}%  sens {fm['sensitivity']:.1f}%  "
                  f"spec {fm['specificity']:.1f}%")
        yt, yp = np.concatenate(all_true), np.concatenate(all_pred)
        mB = metrics(yt, yp)
        print_metrics(mB, "B. Inter-patient, pooled over all folds (realistic class mix)")
        plot_confusion(yt, yp, f"Inter-patient, accuracy {mB['accuracy']:.2f}%",
                       "confusion_inter_patient.png")
        results["inter_patient_pooled"] = mB
        results["inter_patient_folds"] = folds

    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=float)

    print(f"\nDone. Figures, feature_table.csv, metrics.json and model.joblib are in ./{OUT_DIR}/")
    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()

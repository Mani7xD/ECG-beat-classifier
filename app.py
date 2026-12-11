"""
ECG Beat Classifier - Streamlit demo (Hugging Face Space)

Loads model.joblib (trained by python/ecg_classify.py), then either
  1. streams a segment of an MIT-BIH record and compares predictions with the
     cardiologists' beat labels, or
  2. takes an uploaded single-column CSV (360 Hz, mV), detects beats with a
     simple peak detector, and classifies them.

Educational demo only. Not a medical device.
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import wfdb
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import kurtosis, skew

FS, PRE, POST, NOISE = 360, 90, 144, 0.2      # must match training
NORMAL, ABNORMAL = "NLRej", "AaJSVEF"
SOS = butter(4, 0.5, btype="highpass", fs=FS, output="sos")
RECORDS = ["100", "101", "103", "105", "106", "119",
           "200", "203", "208", "213", "233"]

st.set_page_config(page_title="ECG Beat Classifier", page_icon="🫀", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model.joblib")


def beat_features(filt, samples):
    """Same 9 features as training. Returns (features, positions in `samples`)."""
    rr = np.diff(samples) / FS
    F, kept = [], []
    for k in range(1, len(samples) - 1):
        i0, i1 = samples[k] - PRE, samples[k] + POST
        if i0 < 0 or i1 >= len(filt):
            continue
        w = filt[i0:i1 + 1]
        F.append([w.mean(), np.median(w), w.std(ddof=1), w.min(), w.max(),
                  skew(w), kurtosis(w, fisher=False), rr[k - 1], rr[k]])
        kept.append(k)
    return np.array(F), np.array(kept, dtype=int)


def detect_peaks(filt):
    """Very simple R-peak detector for uploaded signals (heuristic)."""
    a = np.abs(filt)
    p, _ = find_peaks(a, height=0.5 * np.percentile(a, 99.5), distance=int(0.25 * FS))
    return p


def plot_result(t, filt, samples, pred, title):
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(t, filt, lw=0.8, color="#444")
    pos = samples / FS
    ax.scatter(pos[pred == 0], filt[samples[pred == 0]], marker="v", s=40,
               color="tab:green", label="predicted normal", zorder=3)
    ax.scatter(pos[pred == 1], filt[samples[pred == 1]], marker="X", s=60,
               color="tab:red", label="predicted abnormal", zorder=3)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("mV (filtered)"); ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


st.title("🫀 ECG Beat Classifier")
st.caption("Normal vs abnormal heartbeat detection: noise → Butterworth high-pass → "
           "statistical beat features → neural network (1 hidden layer, 20 neurons).  "
           "**Educational demo, not a medical device.**")

try:
    model = load_model()
except Exception as e:  # missing or incompatible model file
    st.error(f"Could not load model.joblib: {e}")
    st.stop()

mode = st.sidebar.radio("Input", ["MIT-BIH record", "Upload CSV"])
add_noise = st.sidebar.checkbox(f"Add simulated noise ({NOISE} mV), as in training", value=True)

truth = None
if mode == "MIT-BIH record":
    rec = st.sidebar.selectbox("Record", RECORDS)
    dur = st.sidebar.slider("Segment length (s)", 10, 60, 30)
    start = st.sidebar.slider("Start time (s)", 0, 1700, 0, step=10)
    sf, st_ = start * FS, (start + dur) * FS
    with st.spinner("Streaming from PhysioNet..."):
        r = wfdb.rdrecord(rec, pn_dir="mitdb", channels=[0], sampfrom=sf, sampto=st_)
        a = wfdb.rdann(rec, "atr", pn_dir="mitdb", sampfrom=sf, sampto=st_)
    sig = r.p_signal[:, 0].astype(float)
    syms = np.asarray(a.symbol)
    keep = np.isin(syms, list(NORMAL + ABNORMAL))
    samples = np.asarray(a.sample)[keep] - sf
    truth_all = np.array([int(s in ABNORMAL) for s in syms[keep]])
    st.info("Records 100-233 listed here were part of the training data, so this view "
            "shows how the model behaves, not a fair test. See the repo for the "
            "inter-patient results.")
else:
    up = st.sidebar.file_uploader("CSV: one column of ECG samples in mV, 360 Hz", type=["csv", "txt"])
    if up is None:
        st.write("Upload a single-column CSV (360 Hz, millivolts) to classify its beats.")
        st.stop()
    df = pd.read_csv(up)
    sig = pd.to_numeric(df.select_dtypes("number").iloc[:, 0], errors="coerce").dropna().to_numpy(float)
    if len(sig) < 10 * FS:
        st.error("Need at least 10 seconds of signal (3600 samples at 360 Hz).")
        st.stop()
    samples, truth_all = None, None

rng = np.random.default_rng(0)
noisy = sig + (NOISE * rng.standard_normal(len(sig)) if add_noise else 0.0)
filt = sosfiltfilt(SOS, noisy)
if samples is None:
    samples = detect_peaks(filt)

F, kept = beat_features(filt, samples)
if len(F) == 0:
    st.warning("No usable beats found in this segment.")
    st.stop()

pred = model.predict(F)
prob = model.predict_proba(F)[:, 1]
beat_samples = samples[kept]
t = np.arange(len(filt)) / FS

c1, c2, c3 = st.columns(3)
c1.metric("Beats analysed", len(pred))
c2.metric("Predicted abnormal", int(pred.sum()))
c3.metric("Predicted normal", int((pred == 0).sum()))

st.pyplot(plot_result(t, filt, beat_samples, pred, "Filtered ECG with beat predictions"))

if truth_all is not None:
    y = truth_all[kept]
    acc = (pred == y).mean() * 100
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    st.subheader("Against the cardiologist labels (this segment)")
    st.write(f"Accuracy **{acc:.1f}%** on {len(y)} beats")
    st.table(pd.DataFrame([[tn, fp], [fn, tp]],
                          index=["Actually normal", "Actually abnormal"],
                          columns=["Predicted normal", "Predicted abnormal"]))

with st.expander("Beat-by-beat table"):
    out = pd.DataFrame({"time_s": beat_samples / FS, "P(abnormal)": prob.round(3),
                        "prediction": np.where(pred == 1, "abnormal", "normal")})
    if truth_all is not None:
        out["label"] = np.where(truth_all[kept] == 1, "abnormal", "normal")
    st.dataframe(out, width='stretch')

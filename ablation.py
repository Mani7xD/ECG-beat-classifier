"""
Feature ablation using the cached beats from ecg_classify.py (results/beats_cache.npz).
Inter-patient (leave-records-out) evaluation, repeated over several seeds because
random balancing and weight initialisation move the result by a couple of points.

Run after ecg_classify.py:   python python/ablation.py
"""
import warnings
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")
c = np.load("results/beats_cache.npz", allow_pickle=False)
X, Y, G = c["X"], c["Y"], c["G"]
NAMES = ["Mean", "Median", "Std", "Min", "Max", "Skewness", "Kurtosis", "PreRR", "PostRR"]
CONFIGS = {
    "All 9 features": list(range(9)),
    "Without RR intervals": list(range(7)),
    "RR intervals only": [7, 8],
    "Without Mean/Median": [2, 3, 4, 5, 6, 7, 8],
}
SEEDS = [0, 1, 2]


def run(cols, seed):
    rng = np.random.default_rng(seed)
    yt, yp = [], []
    for f, (tr, te) in enumerate(GroupKFold(5).split(X, Y, groups=G), 1):
        iN, iA = np.where(Y[tr] == 0)[0], np.where(Y[tr] == 1)[0]
        n = min(len(iN), len(iA))
        sel = np.concatenate([rng.choice(iN, n, replace=False), rng.choice(iA, n, replace=False)])
        m = make_pipeline(MinMaxScaler((-1, 1)),
                          MLPClassifier((20,), activation="tanh", max_iter=300, early_stopping=True,
                                        validation_fraction=0.15, n_iter_no_change=6,
                                        random_state=seed * 10 + f))
        m.fit(X[tr][sel][:, cols], Y[tr][sel])
        yp.append(m.predict(X[te][:, cols])); yt.append(Y[te])
    yt, yp = np.concatenate(yt), np.concatenate(yp)
    tp = ((yt == 1) & (yp == 1)).sum(); fn = ((yt == 1) & (yp == 0)).sum()
    fp = ((yt == 0) & (yp == 1)).sum(); tn = ((yt == 0) & (yp == 0)).sum()
    return 100 * (tp + tn) / len(yt), 100 * tp / (tp + fn), 100 * tn / (tn + fp)


print(f"{'Feature set':<24}{'Accuracy':>16}{'Sensitivity':>16}{'Specificity':>16}   (mean ± std over {len(SEEDS)} seeds)")
for name, cols in CONFIGS.items():
    r = np.array([run(cols, s) for s in SEEDS])
    mu, sd = r.mean(0), r.std(0)
    print(f"{name:<24}" + "".join(f"{mu[i]:>10.1f} ±{sd[i]:>4.1f}" for i in range(3)))

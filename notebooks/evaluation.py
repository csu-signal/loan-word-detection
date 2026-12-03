"""Czech evaluation: feature sets x classifiers x settings x splits.

Reads the feature files written by feature_pipeline.py (Datasets/features/) and
evaluates every combination of

  feature set  - which semantic / DNN columns are added to the 7 phonetic distances
                 (FEATURE_SETS below; 'paper' = the original pipeline's features)
  classifier   - the paper's LR / SVM / RF / NN plus XGBoost
  setting      - zero_shot : train on the 12 original pairs, test on Czech
                 retrained : 12 original pairs + Czech train, test on Czech
                 czech_only: train on the Czech pair itself, test on Czech
  split        - alldata / realdist / balanced

Metrics are for the loan class: precision, recall, F1 (threshold 0.5) and
average precision (AP, threshold-free; more stable on the small Czech test sets).

Results are appended to Final_results/czech_features/results.csv; combinations
that are already in the file are skipped, so an interrupted run can be resumed.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch import nn, optim

import feature_pipeline as fp

RESULTS_DIR = fp.ROOT / "Final_results" / "czech_features"
RESULTS_FILE = RESULTS_DIR / "results.csv"

PHON = ["Fast Levenshtein Distance Div Maxlen",
        "Dolgo Prime Distance Div Maxlen",
        "Feature Edit Distance Div Maxlen",
        "Hamming Feature Distance Div Maxlen",
        "Weighted Feature Distance Div Maxlen",
        "Partial Hamming Feature Distance Div Maxlen",
        "plain Levenshtein"]

FEATURE_SETS = {
    # stage 0: original pipeline (old MLP logits + mBERT + XLM-100)
    "paper":           PHON + ["dnn_old", "cos_mbert_old", "cos_xlm_old"],
    # ablations without semantics
    "phon":            PHON,
    # per-pair attention logits (one model per pair -> different scales per pair)
    "attn":            PHON + ["DNN_logits_pair"],
    "attn+old":        PHON + ["DNN_logits_pair", "cos_mbert_old", "cos_xlm_old"],
    "attn+mmbert_gte": PHON + ["DNN_logits_pair", "cos_mmbert", "cos_gte"],
    "attn+gte":        PHON + ["DNN_logits_pair", "cos_gte"],
    "attn+xlmr":       PHON + ["DNN_logits_pair", "cos_xlmr"],
    "attn+bgem3":      PHON + ["DNN_logits_pair", "cos_bgem3"],
    "attn+gte_bgem3":  PHON + ["DNN_logits_pair", "cos_gte", "cos_bgem3"],
    # shared attention logits (ONE model for all pairs -> common scale, no
    # z-scoring needed; this is the fix for the per-pair scale problem)
    "attn_shared":            PHON + ["DNN_logits_shared"],
    "attn_shared+old":        PHON + ["DNN_logits_shared", "cos_mbert_old", "cos_xlm_old"],
    "attn_shared+mmbert_gte": PHON + ["DNN_logits_shared", "cos_mmbert", "cos_gte"],
    "attn_shared+gte":        PHON + ["DNN_logits_shared", "cos_gte"],
    "attn_shared+xlmr":       PHON + ["DNN_logits_shared", "cos_xlmr"],
    "attn_shared+bgem3":      PHON + ["DNN_logits_shared", "cos_bgem3"],
    "attn_shared+gte_bgem3":  PHON + ["DNN_logits_shared", "cos_gte", "cos_bgem3"],
}

# Per-pair models have different logit scales per pair (Czech loans get much
# lower logits than loans of the other pairs), so the *_z variants use logits
# z-scored within each pair (mean/std of that pair's alldata train split, no
# labels used) - see add_zscored_logits(). The shared logits are already on a
# common scale, so no z-variants are generated for attn_shared* sets.
Z_COLUMNS = {"DNN_logits_pair": "DNN_z", "dnn_old": "dnn_old_z"}
FEATURE_SETS.update({
    name.replace("attn", "attn_z") if name.startswith("attn") else f"{name}_z":
        [Z_COLUMNS.get(c, c) for c in cols]
    for name, cols in list(FEATURE_SETS.items())
    if name != "phon" and not name.startswith("attn_shared")
})

SETTINGS = ["zero_shot", "retrained", "czech_only"]
CLASSIFIERS = ["LR", "SVM", "RF", "XGB", "NN"]
KEY = ["setting", "split", "features", "classifier", "seed", "pair"]


# --------------------------------------------------------------------- data

_cache: dict[tuple[str, str, str], pd.DataFrame] = {}


def frame(pair: str, split: str, part: str) -> pd.DataFrame:
    k = (pair, split, part)
    if k not in _cache:
        df = pd.read_csv(fp.split_path(fp.OUT_DIR, pair, split, part))
        _cache[k] = add_zscored_logits(df, pair)
    return _cache[k]


_zstats: dict[tuple[str, str], tuple[float, float]] = {}


def add_zscored_logits(df: pd.DataFrame, pair: str) -> pd.DataFrame:
    """Add per-pair z-scored copies of the DNN logit columns, using mean/std of the
    pair's alldata *train* split (so test data never influences the scaling)."""
    for src, dst in Z_COLUMNS.items():
        if (pair, src) not in _zstats:
            ref = pd.read_csv(fp.split_path(fp.OUT_DIR, pair, "alldata", "train"), usecols=[src])[src]
            _zstats[(pair, src)] = (ref.mean(), ref.std())
        mu, sd = _zstats[(pair, src)]
        df[dst] = (df[src] - mu) / sd
    return df


def training_pairs(setting: str, test_pair: str) -> list[str]:
    original = fp.load_pairs("original")
    if setting == "zero_shot":
        return original
    if setting == "retrained":
        return original + fp.load_pairs("czech")
    if setting == "czech_only":
        return [test_pair]
    raise ValueError(setting)


# -------------------------------------------------------------- classifiers

class PaperMLP(nn.Module):
    """The final NN classifier of the paper / evaluate-czech.ipynb: full-batch Adam,
    lr 1e-5, 5000 epochs, trained on 80% of the training data."""

    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 512), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _fit_predict_nn(x_tr, y_tr, x_te, seed, epochs=5000):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    mu, sd = x_tr.mean(0), x_tr.std(0)
    sd[sd == 0] = 1
    x_tr, x_te = (x_tr - mu) / sd, (x_te - mu) / sd
    x_tr, _, y_tr, _ = train_test_split(x_tr, y_tr, test_size=0.2, random_state=1, stratify=y_tr)
    dev = fp.DEVICE
    xt = torch.tensor(x_tr, dtype=torch.float32, device=dev)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=dev)
    model = PaperMLP(xt.shape[1]).to(dev)
    opt = optim.Adam(model.parameters(), lr=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss_fn(model(xt), yt).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(x_te, dtype=torch.float32, device=dev))).cpu().numpy()


def fit_predict(name: str, x_tr, y_tr, x_te, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Returns (scores, predictions). Scores are probabilities, except for SVM
    (decision function); predictions use the usual 0.5 / 0 threshold."""
    if name == "NN":
        s = _fit_predict_nn(x_tr, y_tr, x_te, seed)
        return s, s >= 0.5
    if name == "LR":
        m = make_pipeline(StandardScaler(), LogisticRegression(random_state=1, max_iter=500))
    elif name == "SVM":  # linear SVM as in the paper; LinearSVC instead of SVC(kernel='linear') for speed
        m = make_pipeline(StandardScaler(), LinearSVC(random_state=1))
        m.fit(x_tr, y_tr)
        s = m.decision_function(x_te)
        return s, s >= 0
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=1000, max_depth=5, random_state=seed, n_jobs=-1)
    elif name == "XGB":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, random_state=seed, eval_metric="logloss",
                              device="cuda" if fp.DEVICE.type == "cuda" else "cpu", tree_method="hist")
    else:
        raise ValueError(name)
    m.fit(x_tr, y_tr)
    s = m.predict_proba(x_te)[:, 1]
    return s, s >= 0.5


# -------------------------------------------------------------------- runner

def _done() -> set:
    if not RESULTS_FILE.exists():
        return set()
    df = pd.read_csv(RESULTS_FILE)
    return set(map(tuple, df[KEY].astype(str).values))


def _append(rows: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_FILE, mode="a", header=not RESULTS_FILE.exists(), index=False)


def evaluate(settings=SETTINGS, splits=fp.SPLITS, feature_sets=FEATURE_SETS, classifiers=CLASSIFIERS,
             seeds=(0,), test_pairs=None) -> pd.DataFrame:
    """Run every combination that is not in results.csv yet; returns all results."""
    test_pairs = test_pairs or fp.load_pairs("czech")
    done = _done()
    for setting in settings:
        for split in splits:
            for fs in feature_sets:
                cols = FEATURE_SETS[fs]
                for clf in classifiers:
                    for seed in seeds:
                        # zero_shot / retrained train one model for all Czech test pairs
                        groups = [test_pairs] if setting != "czech_only" else [[p] for p in test_pairs]
                        for group in groups:
                            todo = [p for p in group
                                    if tuple(map(str, (setting, split, fs, clf, seed, p))) not in done]
                            if not todo:
                                continue
                            t0 = time.time()
                            tr = pd.concat([frame(p, split, "train") for p in training_pairs(setting, group[0])])
                            tests = [(p, frame(p, split, "test")) for p in todo]
                            x_te = np.vstack([te[cols].values for _, te in tests])
                            scores, preds = fit_predict(clf, tr[cols].values, tr["label_bin"].values, x_te, seed)
                            rows, i = [], 0
                            for p, te in tests:
                                n = len(te)
                                y, s, yhat = te["label_bin"].values, scores[i:i + n], preds[i:i + n]
                                i += n
                                rows.append({"setting": setting, "split": split, "features": fs,
                                             "classifier": clf, "seed": seed, "pair": p,
                                             "precision": precision_score(y, yhat, zero_division=0),
                                             "recall": recall_score(y, yhat, zero_division=0),
                                             "f1": f1_score(y, yhat, zero_division=0),
                                             "ap": average_precision_score(y, s),
                                             "n_test": n, "n_loans": int(y.sum()),
                                             "n_train": len(tr), "seconds": round(time.time() - t0, 1)})
                            _append(rows)
                            print(f"{setting:10s} {split:8s} {fs:16s} {clf:4s} seed={seed} "
                                  + " ".join(f"{r['pair']}: F1={r['f1']:.2f} AP={r['ap']:.2f}" for r in rows)
                                  + f"  ({time.time() - t0:.0f}s)", flush=True)
    return pd.read_csv(RESULTS_FILE)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=SETTINGS)
    ap.add_argument("--splits", nargs="+", default=fp.SPLITS)
    ap.add_argument("--features", nargs="+", default=list(FEATURE_SETS))
    ap.add_argument("--classifiers", nargs="+", default=CLASSIFIERS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = ap.parse_args()
    evaluate(a.settings, a.splits, a.features, a.classifiers, a.seeds)

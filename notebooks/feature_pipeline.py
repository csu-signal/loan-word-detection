"""Feature pipeline: attention DNN logits + semantic cosine similarities.

Replaces the per-pair loop of `get_logits_cos_sims_attention.ipynb` with two
independent stages that write to a separate output folder (inputs are never
overwritten):

  Stage A  --attention pair    run_attention(pair)          -> column `DNN_logits_pair`
           One AttentionPairModel per language pair (original design). Loads
           the saved per-pair model if available, trains only if missing.
           --attention shared  run_attention_shared(pairs)  -> column `DNN_logits_shared`
           ONE model trained on the pooled alldata-train rows of all pairs, so
           logits are on the same scale across pairs (fixes the per-pair scale
           problem that breaks zero-shot evaluation). Loads the saved shared
           model if available, trains only if missing.
           --attention both (default): both columns in the same CSVs, so the
           two approaches can be compared directly.
           (The paper-era MLP logits are available as `dnn_old`, copied from
           production_train_test by the old-semantic stage.)

  Stage B  run_semantic(pair, key)    -> column `cos_<key>`
           Cosine similarity between loan_word and original_word under one
           multilingual encoder. Every unique word is embedded once and reused
           for all rows/splits (the old code ran the encoder once per row).
           run_old_semantic(pair) copies the original mBERT / XLM-100 values
           from production_train_test as `cos_mbert_old` / `cos_xlm_old`.

Each stage only adds/overwrites its own columns, so stages can be run in any
order and new semantic models can be added later without recomputing others.

Input : Datasets/train_test_split/{pair}/{split}/{pair}-{part}_production_{split}.csv
Output: Datasets/features/{pair}/{split}/{pair}-{part}_production_{split}.csv
        (same layout as production_train_test, so evaluation notebooks only
        need a different prefix)

CLI examples (run from the notebooks/ folder, venv active):
  python feature_pipeline.py --pairs czech --stage attention
  python feature_pipeline.py --pairs all --stage attention --attention shared
  python feature_pipeline.py --pairs all --stage semantic --models mmbert gte
  python feature_pipeline.py --pairs all --stage all
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import panphon
import torch
from sklearn.model_selection import train_test_split
from torch import nn, optim

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "Datasets" / "train_test_split"
OLD_DIR = ROOT / "Datasets" / "production_train_test"
OUT_DIR = ROOT / "Datasets" / "features"
MODEL_DIR = ROOT / "torch_models" / "attention"
NOTEBOOK_SHARED_MODEL = ROOT / "models" / "attention_shared.pt"  # raw state_dict from the notebook

# Logit column names (all coexist in the same CSVs for comparison).
COL_PAIR = "DNN_logits_pair"      # per-pair attention models (original design)
COL_SHARED = "DNN_logits_shared"  # one shared model for all pairs
SHARED_MAXLEN_CAP = 32            # 99.9% of PanPhon sequences are <= 29 positions

SPLITS = ["alldata", "realdist", "balanced"]
PARTS = ["train", "test"]

# Multilingual encoders for the semantic feature. `pooling` = how token vectors
# become one word vector: 'mean' (masked mean, for MLM models) or 'cls'
# (first token, for models trained as sentence embedders).
SEMANTIC_MODELS = {
    "mmbert": {"hf": "jhu-clsp/mmBERT-base", "pooling": "mean"},               # current (krstff)
    "gte":    {"hf": "Alibaba-NLP/gte-multilingual-base", "pooling": "cls"},  # current (krstff)
    "xlmr":   {"hf": "FacebookAI/xlm-roberta-base", "pooling": "mean"},
    "bgem3":  {"hf": "BAAI/bge-m3", "pooling": "cls"},
}
# Original features from production_train_test (old MLP logits, mBERT, XLM-100)
OLD_SEMANTIC = {"cos_mbert_old": "MBERT_cos_sim", "cos_xlm_old": "XLM_cos_sim", "dnn_old": "DNN_logits"}

# Same truncation as the original notebooks (CLS + up to 3 subwords + SEP).
MAX_TOKENS = 5
EMBED_BATCH = 256

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- io

def load_pairs(which: str = "czech") -> list[str]:
    """'czech' -> language-pairs-czech.json, 'original' -> language-pairs.json,
    'all' -> both, or a comma-separated list of pair names."""
    files = {"czech": ["language-pairs-czech.json"],
             "original": ["language-pairs.json"],
             "all": ["language-pairs.json", "language-pairs-czech.json"]}
    if which not in files:
        return [p.strip() for p in which.split(",") if p.strip()]
    pairs = []
    for f in files[which]:
        with open(ROOT / f, encoding="utf-8") as fh:
            cfg = json.load(fh)
        pairs += [f"{v['target']['name']}-{v['source']['name']}" for v in cfg.values()]
    return pairs


def split_path(base: Path, pair: str, split: str, part: str) -> Path:
    return base / pair / split / f"{pair}-{part}_production_{split}.csv"


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.loc[:, ~df.columns.str.startswith("Unnamed")]


def load_frames(pair: str) -> dict[tuple[str, str], pd.DataFrame]:
    """Current state of a pair: the output file if it exists, else the input split."""
    frames = {}
    for s in SPLITS:
        for p in PARTS:
            out = split_path(OUT_DIR, pair, s, p)
            df = _read(out) if out.exists() else _read(split_path(IN_DIR, pair, s, p))
            if not out.exists():
                # some inputs were overwritten by an earlier run of the old notebook
                df = df.drop(columns=["DNN_logits", "MBERT_cos_sim", "XLM_cos_sim"], errors="ignore")
            # one-time migration: old per-pair column name -> DNN_logits_pair
            if "DNN_logits" in df.columns and COL_PAIR not in df.columns:
                df = df.rename(columns={"DNN_logits": COL_PAIR})
            frames[(s, p)] = df
    return frames


def save_frames(pair: str, frames: dict[tuple[str, str], pd.DataFrame]) -> None:
    for (s, p), df in frames.items():
        out = split_path(OUT_DIR, pair, s, p)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)


def has_column(pair: str, col: str) -> bool:
    out = split_path(OUT_DIR, pair, "alldata", "test")
    return out.exists() and col in pd.read_csv(out, nrows=0).columns


# ------------------------------------------------------- stage A: attention

class AttentionPairModel(nn.Module):
    """Copied unchanged from get_logits_cos_sims_attention.ipynb (krstff).
    Cross-attention between the PanPhon sequences of the two words -> one logit."""

    def __init__(self, feat_dim=24, hidden=64, heads=4, mlp_hidden=128, dropout=0.3):
        super().__init__()
        self.loan_emb = nn.Linear(feat_dim, hidden)
        self.orig_emb = nn.Linear(feat_dim, hidden)
        self.attn_loan2orig = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=dropout)
        self.attn_orig2loan = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(4 * hidden, mlp_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(mlp_hidden, 1))
        self.last_alignment = None

    @staticmethod
    def _masked_mean(x, mask):
        m = mask.unsqueeze(-1).float()
        return (x * m).sum(1) / m.sum(1).clamp(min=1.0)

    def forward(self, loan, orig, loan_mask, orig_mask):
        l, o = self.loan_emb(loan), self.orig_emb(orig)
        l_att, w_l2o = self.attn_loan2orig(l, o, o, key_padding_mask=~orig_mask.bool(),
                                           need_weights=True, average_attn_weights=True)
        o_att, w_o2l = self.attn_orig2loan(o, l, l, key_padding_mask=~loan_mask.bool(),
                                           need_weights=True, average_attn_weights=True)
        self.last_alignment = (w_l2o, w_o2l)
        x = torch.cat([self._masked_mean(l, loan_mask), self._masked_mean(o, orig_mask),
                       self._masked_mean(l_att, loan_mask), self._masked_mean(o_att, orig_mask)], dim=1)
        logits = self.classifier(x).squeeze(-1)
        return torch.sigmoid(logits), logits, self.last_alignment

    def fit(self, train, val, n_epochs=100, batch_size=256, lr=0.001, weight_decay=1e-4,
            early_stop_patience=15, verbose_every=5):
        """train/val = (loan, orig, loan_mask, orig_mask, y). Early stopping on val loss."""
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        loan_tr, orig_tr, lm_tr, om_tr, y_tr = train
        n = len(y_tr)
        best_val, best_state, bad_epochs = float("inf"), None, 0
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        for epoch in range(n_epochs):
            self.train()
            perm = torch.randperm(n, device=loan_tr.device)
            epoch_loss, correct = 0.0, 0
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                logits = self(loan_tr[idx], orig_tr[idx], lm_tr[idx], om_tr[idx])[1]
                loss = criterion(logits, y_tr[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)
                correct += int(((logits >= 0) == (y_tr[idx] >= 0.5)).sum())
            self.eval()
            with torch.no_grad():
                vlogits = self(*val[:4])[1]
                vloss = criterion(vlogits, val[4]).item()
                vacc = float(((vlogits >= 0) == (val[4] >= 0.5)).float().mean())
            tloss, tacc = epoch_loss / n, correct / n
            for k, v in zip(history, (tloss, vloss, tacc, vacc)):
                history[k].append(v)
            if epoch % verbose_every == 0:
                print(f"  epoch {epoch:3d} | train loss {tloss:.4f} acc {tacc:.3f} | val loss {vloss:.4f} acc {vacc:.3f}")
            if vloss < best_val - 1e-4:
                best_val, bad_epochs = vloss, 0
                best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= early_stop_patience:
                    print(f"  early stopping at epoch {epoch} (best val loss {best_val:.4f})")
                    break
        if best_state is not None:
            self.load_state_dict(best_state)
        self.eval()
        return history


_FT = None


def _feature_table():
    global _FT
    if _FT is None:
        _FT = panphon.FeatureTable()
    return _FT


def _sequences(words: pd.Series) -> list[np.ndarray]:
    ft = _feature_table()
    dim = len(ft.word_to_vector_list("a", numeric=True)[0])
    out = []
    for w in words.astype(str):
        v = ft.word_to_vector_list(w, numeric=True)
        out.append(np.asarray(v if v else [[0.0] * dim], dtype=np.float32))
    return out


def _pad(seqs: list[np.ndarray], t_max: int) -> tuple[torch.Tensor, torch.Tensor]:
    dim = seqs[0].shape[1]
    x = np.zeros((len(seqs), t_max, dim), dtype=np.float32)
    m = np.zeros((len(seqs), t_max), dtype=np.float32)
    for i, s in enumerate(seqs):
        t = max(1, min(len(s), t_max))
        x[i, :t] = s[:t]
        m[i, :t] = 1.0
    return torch.from_numpy(x).to(DEVICE), torch.from_numpy(m).to(DEVICE)


def _tensors(df: pd.DataFrame, maxlen: tuple[int, int]):
    loan, lm = _pad(_sequences(df["loan_word_epitran"]), maxlen[0])
    orig, om = _pad(_sequences(df["original_word_epitran"]), maxlen[1])
    return loan, orig, lm, om


@torch.no_grad()
def _logits(model, df, maxlen, batch=4096) -> np.ndarray:
    loan, orig, lm, om = _tensors(df, maxlen)
    out = [model(loan[i:i + batch], orig[i:i + batch], lm[i:i + batch], om[i:i + batch])[1]
           for i in range(0, len(df), batch)]
    return torch.cat(out).cpu().numpy()


def run_attention(pair: str, force: bool = False) -> None:
    """Per-pair attention model (original design) -> column DNN_logits_pair."""
    if not force and has_column(pair, COL_PAIR):
        print(f"[attention:pair] {pair}: already done, skipping (force=True to redo)")
        return
    t0 = time.time()
    frames = load_frames(pair)
    model_path = MODEL_DIR / f"{pair}.pt"
    if model_path.exists():
        ck = torch.load(model_path, map_location="cpu")
        maxlen = tuple(ck["maxlen"])
        feat_dim = ck["state_dict"]["loan_emb.weight"].shape[1]
        model = AttentionPairModel(feat_dim=feat_dim).to(DEVICE)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"[attention:pair] {pair}: loaded {model_path.name}, maxlen={maxlen}")
    else:
        tr, te = frames[("alldata", "train")], frames[("alldata", "test")]

        # pair-specific max lengths from the alldata split (as in the original notebook)
        lens = lambda col: max(len(s) for s in _sequences(pd.concat([tr[col], te[col]])))
        maxlen = (lens("loan_word_epitran"), lens("original_word_epitran"))

        y = tr["label_bin"].values
        idx_tr, idx_va = train_test_split(np.arange(len(tr)), test_size=0.2, random_state=1, stratify=y)
        to_y = lambda idx: torch.tensor(y[idx], dtype=torch.float32, device=DEVICE)
        train = (*_tensors(tr.iloc[idx_tr], maxlen), to_y(idx_tr))
        val = (*_tensors(tr.iloc[idx_va], maxlen), to_y(idx_va))

        torch.manual_seed(666)
        np.random.seed(666)
        model = AttentionPairModel(feat_dim=train[0].shape[-1]).to(DEVICE)
        print(f"[attention:pair] {pair}: training on {len(idx_tr)} rows (val {len(idx_va)}), maxlen={maxlen}, device={DEVICE}")
        history = model.fit(train, val)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "maxlen": maxlen}, model_path)
        with open(MODEL_DIR / f"{pair}-history.json", "w") as fh:
            json.dump(history, fh)
        print(f"[attention:pair] {pair}: trained, best val loss {min(history['val_loss']):.4f}")

    for key, df in frames.items():
        df[COL_PAIR] = _logits(model, df, maxlen)
    save_frames(pair, frames)
    print(f"[attention:pair] {pair}: done in {time.time() - t0:.0f}s")


# ------------------------------------------- stage A2: shared attention (all pairs)

def _pad_cpu(seqs: list[np.ndarray], t_max: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Like _pad but stays on CPU (for building the pooled training tensors)."""
    dim = seqs[0].shape[1]
    x = np.zeros((len(seqs), t_max, dim), dtype=np.float32)
    m = np.zeros((len(seqs), t_max), dtype=np.float32)
    for i, s in enumerate(seqs):
        t = max(1, min(len(s), t_max))
        x[i, :t] = s[:t]
        m[i, :t] = 1.0
    return torch.from_numpy(x), torch.from_numpy(m)


def _train_shared_model(pair_list: list[str]) -> AttentionPairModel:
    """One model on the pooled alldata-train rows of all pairs (notebook Phase 1)."""
    dim = len(_feature_table().word_to_vector_list("a", numeric=True)[0])
    chunks, ys = [], []
    for pair in pair_list:
        frames = load_frames(pair)
        tr = frames[("alldata", "train")]
        loan, lm = _pad_cpu(_sequences(tr["loan_word_epitran"]), SHARED_MAXLEN_CAP)
        orig, om = _pad_cpu(_sequences(tr["original_word_epitran"]), SHARED_MAXLEN_CAP)
        chunks.append((loan, orig, lm, om))
        ys.append(tr["label_bin"].values)
    loan_all = torch.cat([c[0] for c in chunks], 0)
    orig_all = torch.cat([c[1] for c in chunks], 0)
    lm_all = torch.cat([c[2] for c in chunks], 0)
    om_all = torch.cat([c[3] for c in chunks], 0)
    del chunks
    y_all = np.concatenate(ys)
    balance = {int(k): int(v) for k, v in pd.Series(y_all).value_counts().items()}
    print(f"[attention:shared] pooled {len(loan_all)} rows from {len(pair_list)} pairs, balance={balance}")

    idx_tr, idx_va = train_test_split(np.arange(len(loan_all)), test_size=0.2,
                                      random_state=1, stratify=y_all)
    dev = lambda t: t.to(DEVICE)
    train = (dev(loan_all[idx_tr]), dev(orig_all[idx_tr]), dev(lm_all[idx_tr]), dev(om_all[idx_tr]),
             torch.tensor(y_all[idx_tr], dtype=torch.float32, device=DEVICE))
    val = (dev(loan_all[idx_va]), dev(orig_all[idx_va]), dev(lm_all[idx_va]), dev(om_all[idx_va]),
           torch.tensor(y_all[idx_va], dtype=torch.float32, device=DEVICE))
    del loan_all, orig_all, lm_all, om_all

    torch.manual_seed(666)
    np.random.seed(666)
    model = AttentionPairModel(feat_dim=dim).to(DEVICE)
    history = model.fit(train, val)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "shared-history.json", "w") as fh:
        json.dump(history, fh)
    print(f"[attention:shared] trained, best val loss {min(history['val_loss']):.4f}")
    return model


def _load_or_train_shared(pair_list: list[str]) -> tuple[AttentionPairModel, int, list | None]:
    """Returns (model, maxlen, trained_pairs); trained_pairs=None = trained elsewhere (notebook)."""
    ck_path = MODEL_DIR / "shared.pt"
    ck = None
    if ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu")
        # trained_pairs=None means the model was trained elsewhere (notebook) - trust it
        if ck.get("pairs") is not None and sorted(ck["pairs"]) != sorted(pair_list):
            print(f"[attention:shared] {ck_path.name} was trained on a different pair set -> retraining")
            ck = None
    if ck is not None:
        trained = ck.get("pairs")
        model = AttentionPairModel(feat_dim=ck["state_dict"]["loan_emb.weight"].shape[1]).to(DEVICE)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        n = "unknown (notebook)" if trained is None else str(len(trained))
        print(f"[attention:shared] loaded {ck_path.name} (trained on {n} pairs)")
        return model, int(ck["maxlen"]), trained
    if NOTEBOOK_SHARED_MODEL.exists():
        state = torch.load(NOTEBOOK_SHARED_MODEL, map_location="cpu")
        print(f"[attention:shared] NOTE: using raw notebook model {NOTEBOOK_SHARED_MODEL.name} "
              f"(no metadata - assuming it was trained on the full pair set)")
        model = AttentionPairModel(feat_dim=state["loan_emb.weight"].shape[1]).to(DEVICE)
        model.load_state_dict(state)
        model.eval()
        return model, SHARED_MAXLEN_CAP, None
    return _train_shared_model(pair_list), SHARED_MAXLEN_CAP, list(pair_list)


def run_attention_shared(pair_list: list[str], force: bool = False) -> None:
    """One shared attention model for all pairs -> column DNN_logits_shared."""
    if not force and all(has_column(p, COL_SHARED) for p in pair_list):
        ck_path = MODEL_DIR / "shared.pt"
        if ck_path.exists():
            ck = torch.load(ck_path, map_location="cpu")
            if ck.get("pairs") is None or sorted(ck["pairs"]) == sorted(pair_list):
                print(f"[attention:shared] all pairs already done, skipping (force=True to redo)")
                return
    t0 = time.time()
    model, maxlen, trained_pairs = _load_or_train_shared(pair_list)
    for pair in pair_list:
        frames = load_frames(pair)
        for (s, p), df in frames.items():
            df[COL_SHARED] = _logits(model, df, (maxlen, maxlen))
        save_frames(pair, frames)
        print(f"[attention:shared] {pair}: done")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "maxlen": maxlen, "pairs": trained_pairs},
               MODEL_DIR / "shared.pt")
    print(f"[attention:shared] total {time.time() - t0:.0f}s, checkpoint -> {MODEL_DIR.name}/shared.pt")


# --------------------------------------------------------- stage B: semantic

_loaded = {}


def _encoder(key: str):
    if key not in _loaded:
        from transformers import AutoModel, AutoTokenizer
        _loaded.clear()  # keep at most one encoder in (GPU) memory
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        name = SEMANTIC_MODELS[key]["hf"]
        dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name, dtype=dtype).to(DEVICE).eval()
        _loaded[key] = (tok, model)
    return _loaded[key]


@torch.no_grad()
def embed_words(words: list[str], key: str) -> dict[str, np.ndarray]:
    """L2-normalised vector for each unique word."""
    tok, model = _encoder(key)
    pooling = SEMANTIC_MODELS[key]["pooling"]
    uniq = sorted(set(words), key=len)  # similar lengths per batch -> less padding
    vecs = {}
    for i in range(0, len(uniq), EMBED_BATCH):
        batch = uniq[i:i + EMBED_BATCH]
        enc = tok(batch, truncation=True, padding=True, max_length=MAX_TOKENS, return_tensors="pt").to(DEVICE)
        h = model(**enc).last_hidden_state.float()
        if pooling == "cls":
            v = h[:, 0]
        else:
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
        v = torch.nn.functional.normalize(v, dim=1).cpu().numpy()
        vecs.update(zip(batch, v))
    return vecs


def run_semantic(pair: str, key: str, force: bool = False) -> None:
    col = f"cos_{key}"
    if not force and has_column(pair, col):
        print(f"[semantic] {pair}: {col} already done, skipping")
        return
    t0 = time.time()
    frames = load_frames(pair)
    words = [w for df in frames.values() for c in ("loan_word", "original_word") for w in df[c].astype(str)]
    vecs = embed_words(words, key)
    for df in frames.values():
        a = np.stack([vecs[w] for w in df["loan_word"].astype(str)])
        b = np.stack([vecs[w] for w in df["original_word"].astype(str)])
        df[col] = (a * b).sum(1)
    save_frames(pair, frames)
    print(f"[semantic] {pair}: {col} for {len(set(words))} unique words in {time.time() - t0:.0f}s")


def run_old_semantic(pair: str, force: bool = False) -> None:
    """Copy the original mBERT / XLM-100 similarities (computed by the old notebook)
    from production_train_test. Rows are matched by position after checking that
    the word pairs are identical."""
    if not force and all(has_column(pair, c) for c in OLD_SEMANTIC):
        print(f"[old semantic] {pair}: already done, skipping")
        return
    frames = load_frames(pair)
    for (s, p), df in frames.items():
        old = _read(split_path(OLD_DIR, pair, s, p))
        same = (len(old) == len(df)
                and (old["loan_word"].astype(str).values == df["loan_word"].astype(str).values).all()
                and (old["original_word"].astype(str).values == df["original_word"].astype(str).values).all())
        if not same:
            raise ValueError(f"{pair} {s} {p}: production_train_test rows do not match the input split")
        for new, src in OLD_SEMANTIC.items():
            df[new] = old[src].values
    save_frames(pair, frames)
    print(f"[old semantic] {pair}: copied {list(OLD_SEMANTIC)}")


# ------------------------------------------------------------------- driver

def run(pairs="czech", stage="all", models=("mmbert", "gte"), old=True, force=False,
        attention="both") -> None:
    pair_list = load_pairs(pairs) if isinstance(pairs, str) else list(pairs)
    random.seed(7)
    t0 = time.time()
    if stage in ("attention", "all"):
        if attention in ("pair", "both"):
            for pair in pair_list:
                run_attention(pair, force)
        if attention in ("shared", "both"):
            run_attention_shared(pair_list, force)
    if stage in ("semantic", "all"):
        if old:
            for pair in pair_list:
                run_old_semantic(pair, force)
        for key in models:  # outer loop over models: each encoder is loaded once
            for pair in pair_list:
                run_semantic(pair, key, force)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="czech", help="czech | original | all | Pair-A,Pair-B")
    ap.add_argument("--stage", default="all", choices=["attention", "semantic", "all"])
    ap.add_argument("--attention", default="both", choices=["pair", "shared", "both"],
                    help="which attention logits to (re)compute; 'both' keeps both columns for comparison")
    ap.add_argument("--models", nargs="+", default=["mmbert", "gte"], choices=list(SEMANTIC_MODELS))
    ap.add_argument("--no-old", action="store_true", help="skip copying the original mBERT/XLM values")
    ap.add_argument("--force", action="store_true", help="recompute columns that already exist")
    a = ap.parse_args()
    run(a.pairs, a.stage, a.models, not a.no_old, a.force, a.attention)

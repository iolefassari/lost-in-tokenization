"""Where does lexical stress live in the RVQ hierarchy?

For every token we take the codec's continuous code vectors on the frames of
the two alternating syllable nuclei, average them per nucleus, and use the
difference (early minus late) as the input of a linear probe that predicts
which of the two syllables is stressed. Two families of probes:

* ``level``  - codebook k alone: what does this level add?
* ``prefix`` - the first k codebooks together: what is recoverable at this bitrate?

Probes are linear and cross-validated leaving whole words out, so a high score
means stress is linearly readable from the codes of unseen words.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .analysis import grouped_cv
from .codecs import Codec, Encoded, frames_in


def nucleus_diff(emb: np.ndarray, frame_rate: float, nuclei: dict, s_early: int, s_late: int) -> np.ndarray:
    T = emb.shape[1]
    a = emb[:, frames_in(*nuclei[s_early], frame_rate, T)].mean(axis=1)
    b = emb[:, frames_in(*nuclei[s_late], frame_rate, T)].mean(axis=1)
    return a - b


def run_probes(codec: Codec, encoded: dict[str, Encoded], rows: pd.DataFrame, nuclei: dict[str, dict],
               levels: list[int], prefixes: list[int], n_splits: int = 5, C: float = 0.1) -> pd.DataFrame:
    """``rows``: contrast rows (item_id, set_id, s_early, s_late, label) of the tokens to probe.
    ``nuclei``: item_id -> {syllable: (t0, t1)}. ``levels`` are 0-based, ``prefixes`` are counts."""
    rows = rows[rows.item_id.isin(encoded.keys())].reset_index(drop=True)
    results = []
    jobs = [("level", k) for k in levels if k < codec.max_levels] + \
           [("prefix", k) for k in prefixes if k <= codec.max_levels]
    for mode, k in jobs:
        cache: dict[str, np.ndarray] = {}
        feats = []
        for r in rows.itertuples():
            if r.item_id not in cache:
                enc = encoded[r.item_id]
                cache[r.item_id] = codec.level_embeddings(enc, k) if mode == "level" else codec.prefix_embeddings(enc, k)
            feats.append(nucleus_diff(cache[r.item_id], codec.frame_rate, nuclei[r.item_id], r.s_early, r.s_late))
        X = np.stack(feats)
        cols = [f"x{i}" for i in range(X.shape[1])]
        d = pd.concat([rows[["set_id", "label"]], pd.DataFrame(X, columns=cols)], axis=1)
        res = grouped_cv(d, cols, n_splits=n_splits, C=C)
        n_books = 1 if mode == "level" else k
        results.append({"codec": codec.name, "mode": mode, "k": k, "dim": X.shape[1],
                        "kbps": codec.kbps(n_books) if mode == "prefix" else np.nan, **res})
    return pd.DataFrame(results)


def run_control_probes(codec: Codec, encoded: dict[str, Encoded], items: pd.DataFrame, levels: list[int],
                       prefixes: list[int], n_splits: int = 5, C: float = 0.1) -> pd.DataFrame:
    """Positive control of the extraction: can the same vectors tell the voices apart?

    The probe sees the mean code vector over the target word and predicts which voice is
    speaking (chance = 1 / number of voices), with the same linear model and the same
    leave-words-out folds as the stress probes. Voice identity is something any codec must
    encode, so a codec whose vectors are at chance for stress but identify the voice is being
    read correctly and simply does not expose stress linearly; chance on both would point to
    a bug in how the vectors are extracted.

    ``items``: tokens of one language with item_id, set_id, voice and word = (t0, t1).
    """
    items = items[items.item_id.isin(encoded.keys())].reset_index(drop=True)
    y, groups = items.voice.to_numpy(), items.set_id.to_numpy()
    n_classes = len(np.unique(y))
    results = []
    jobs = [("level", k) for k in levels if k < codec.max_levels] + \
           [("prefix", k) for k in prefixes if k <= codec.max_levels]
    for mode, k in jobs:
        feats = []
        for r in items.itertuples():
            enc = encoded[r.item_id]
            emb = codec.level_embeddings(enc, k) if mode == "level" else codec.prefix_embeddings(enc, k)
            feats.append(emb[:, frames_in(r.word[0], r.word[1], codec.frame_rate, emb.shape[1])].mean(axis=1))
        X = np.stack(feats)
        pred = np.empty(len(y), dtype=object)
        for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(groups)))).split(X, y, groups):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
            pred[te] = clf.fit(X[tr], y[tr]).predict(X[te])
        results.append({"codec": codec.name, "mode": mode, "k": k, "dim": X.shape[1], "n": len(y),
                        "n_classes": n_classes, "chance": 1 / n_classes,
                        "bal_acc": float(balanced_accuracy_score(y, pred.astype(str)))})
    return pd.DataFrame(results)

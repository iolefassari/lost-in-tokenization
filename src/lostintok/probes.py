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

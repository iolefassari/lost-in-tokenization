"""From per-syllable measurements to contrast rows, classifiers and baselines.

The unit of analysis is a *contrast row*: one token (audio item) seen through
one minimal-pair contrast of its set. With syllables ``s_early < s_late`` being
the two stress positions that alternate in the contrast, the features are
differences ``cue(s_early) - cue(s_late)`` and the label is 1 when the early
syllable is the stressed one.

All cross-validation is grouped by ``set_id``: the classifier is always tested
on words it has never seen, so it cannot succeed by memorising lexical items.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .acoustics import CUES

SURFACE = ("word_dur_ms", "utt_dur_ms", "word_f0_hz", "word_int_db", "word_centroid_hz")


def stress_positions(pairs: pd.DataFrame) -> dict[tuple[str, str], int]:
    """(set_id, form) -> stressed syllable."""
    return {(r.set_id, r.form): int(r.stressed_syl) for r in pairs.itertuples()}


def contrast_properties(pairs: pd.DataFrame) -> dict[tuple[str, str, str], dict]:
    """(set_id, form_x, form_y) -> properties of that contrast.

    Defined per contrast, not per set: in the triple càpitano / capitàno / capitanò
    the A-B contrast is purely prosodic while A-C and B-C also change the final vowel.
    """
    seg = {(r.set_id, r.form): r.segments for r in pairs.itertuples()}
    orth = {(r.set_id, r.form): r.orth_standard for r in pairs.itertuples()}
    out = {}
    for set_id, forms in contrasts(pairs).items():
        for x, y in forms:
            out[(set_id, x, y)] = {
                "seg_identical": seg[(set_id, x)] == seg[(set_id, y)],
                "orth_distinct": orth[(set_id, x)] != orth[(set_id, y)],
            }
    return out


def contrasts(pairs: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
    """set_id -> unordered pairs of forms (a triple such as càpitano/capitàno/capitanò gives three)."""
    out = {}
    for set_id, g in pairs.groupby("set_id"):
        out[set_id] = list(combinations(sorted(g.form), 2))
    return out


def contrast_rows(items: pd.DataFrame, syl: pd.DataFrame, pairs: pd.DataFrame, cues=CUES) -> pd.DataFrame:
    """Build contrast rows.

    ``items``: one row per token with item_id, set_id, base_form, donor_form
               (donor_form is NaN for unmanipulated tokens) and any metadata to carry along.
    ``syl``:   one row per (item_id, [codec, k,] syllable) with the cue columns.
    Extra key columns present in ``syl`` (e.g. codec, k) are kept, so the same
    function serves the original audio and every codec condition.
    """
    pos = stress_positions(pairs)
    pairs_by_set = contrasts(pairs)
    props = contrast_properties(pairs)
    keys = [c for c in syl.columns if c not in (*cues, "item_id", "syllable")]
    wide = syl.pivot_table(index=["item_id", *keys], columns="syllable", values=list(cues))
    meta = items.set_index("item_id")

    rows = []
    for idx, vals in wide.iterrows():
        item_id = idx[0] if isinstance(idx, tuple) else idx
        key_vals = dict(zip(keys, idx[1:])) if isinstance(idx, tuple) else {}
        m = meta.loc[item_id]
        base = m.base_form
        donor = m.donor_form if isinstance(m.donor_form, str) else None
        for x, y in pairs_by_set[m.set_id]:
            if base not in (x, y) or (donor is not None and donor not in (x, y)):
                continue
            sx, sy = pos[(m.set_id, x)], pos[(m.set_id, y)]
            early, late = min(sx, sy), max(sx, sy)
            row = {"item_id": item_id, **key_vals, "contrast": f"{m.set_id}:{x}-{y}",
                   "s_early": early, "s_late": late, **props[(m.set_id, x, y)],
                   "label": int(pos[(m.set_id, base)] == early)}
            if donor is not None:
                row["label_donor"] = int(pos[(m.set_id, donor)] == early)
            for c in cues:
                row[f"d_{c}"] = vals[(c, early)] - vals[(c, late)]
            rows.append(row)
    out = pd.DataFrame(rows)
    return out.merge(items, on="item_id", how="left")


def contrast_index(items: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Contrast rows without measurements, for unmanipulated tokens (used by the probes)."""
    pos = stress_positions(pairs)
    pairs_by_set = contrasts(pairs)
    props = contrast_properties(pairs)
    rows = []
    for m in items.itertuples():
        for x, y in pairs_by_set[m.set_id]:
            if m.form not in (x, y):
                continue
            early, late = sorted((pos[(m.set_id, x)], pos[(m.set_id, y)]))
            rows.append({"item_id": m.item_id, "set_id": m.set_id, "contrast": f"{m.set_id}:{x}-{y}",
                         "s_early": early, "s_late": late, **props[(m.set_id, x, y)],
                         "label": int(pos[(m.set_id, m.form)] == early)})
    return pd.DataFrame(rows)


def _clf(C: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def grouped_cv(df: pd.DataFrame, features: list[str], label: str = "label", group: str = "set_id",
               n_splits: int = 5, C: float = 1.0) -> dict:
    """Leave-words-out cross-validation of a logistic classifier.

    Rows with a missing feature are left out and counted. If what is left cannot be cross-validated
    (fewer than two words, or one class only: a reconstruction without pitch, for example) the scores
    are NaN and ``n`` is 0.
    """
    d = df.dropna(subset=list(features) + [label])
    X, y, g = d[list(features)].to_numpy(float), d[label].to_numpy(int), d[group].to_numpy()
    nothing = {"n": 0, "n_dropped_nan": int(len(df) - len(d)), "bal_acc": np.nan, "auc": np.nan}
    n_splits = min(n_splits, len(np.unique(g)))
    if n_splits < 2 or len(np.unique(y)) < 2:
        return nothing
    proba = np.full(len(d), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, g):
        if len(np.unique(y[tr])) < 2:
            continue
        proba[te] = _clf(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    ok = ~np.isnan(proba)
    if not ok.any():
        return nothing
    return {
        "n": int(ok.sum()),
        "n_dropped_nan": int(len(df) - len(d)),
        "bal_acc": float(balanced_accuracy_score(y[ok], proba[ok] > 0.5)),
        "auc": float(roc_auc_score(y[ok], proba[ok])) if len(np.unique(y[ok])) == 2 else np.nan,
    }


def grouped_transfer(train: pd.DataFrame, test: pd.DataFrame, features: list[str], label: str = "label",
                     group: str = "set_id", n_splits: int = 5, C: float = 1.0) -> dict:
    """Train on one condition (e.g. original audio), test on another (e.g. after a codec),
    with the same leave-words-out folds, so the test words are always unseen."""
    tr_d = train.dropna(subset=list(features) + [label])
    te_d = test.dropna(subset=list(features) + [label])
    sets = np.array(sorted(set(tr_d[group]) | set(te_d[group])))
    n_splits = min(n_splits, len(sets))
    nothing = {"n": 0, "bal_acc": np.nan, "auc": np.nan}
    if n_splits < 2 or len(te_d) == 0:
        return nothing
    y_all, p_all = [], []
    for _, te_sets_idx in GroupKFold(n_splits=n_splits).split(sets, groups=sets):
        te_sets = set(sets[te_sets_idx])
        a = tr_d[~tr_d[group].isin(te_sets)]
        b = te_d[te_d[group].isin(te_sets)]
        if len(b) == 0 or a[label].nunique() < 2:
            continue
        clf = _clf(C).fit(a[list(features)].to_numpy(float), a[label].to_numpy(int))
        p_all.append(clf.predict_proba(b[list(features)].to_numpy(float))[:, 1])
        y_all.append(b[label].to_numpy(int))
    if not y_all:
        return nothing
    y, p = np.concatenate(y_all), np.concatenate(p_all)
    return {"n": len(y), "bal_acc": float(balanced_accuracy_score(y, p > 0.5)),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan}


def cue_auc(df: pd.DataFrame, cues=CUES, label: str = "label") -> dict[str, float]:
    """Single-cue AUC, no training: a positive difference should mean 'early syllable stressed'."""
    out = {}
    for c in cues:
        d = df.dropna(subset=[f"d_{c}", label])
        out[c] = float(roc_auc_score(d[label], d[f"d_{c}"])) if d[label].nunique() == 2 else np.nan
    return out


def donor_following(train: pd.DataFrame, manipulated: pd.DataFrame, features: list[str], n_splits: int = 5) -> pd.DataFrame:
    """For cue-transplant stimuli: how often does a classifier trained on natural tokens
    side with the donor (the token that supplied the cues) rather than the base?"""
    rows = []
    for cond, g in manipulated.groupby("condition"):
        if "label_donor" in g and g.label_donor.notna().any():
            g = g.dropna(subset=["label_donor"])
            res = grouped_transfer(train, g.assign(label=g.label_donor.astype(int)), features, n_splits=n_splits)
            rows.append({"condition": cond, "n": res["n"], "follows_donor": res["bal_acc"], "base_accuracy": np.nan})
        else:  # 'resynth': no donor, this is the resynthesis-artefact control
            res = grouped_transfer(train, g, features, n_splits=n_splits)
            rows.append({"condition": cond, "n": res["n"], "follows_donor": np.nan, "base_accuracy": res["bal_acc"]})
    return pd.DataFrame(rows)


def surface_baseline(rows: pd.DataFrame, features=SURFACE, n_splits: int = 5) -> dict:
    """Quality check borrowed from the text benchmark: can crude, stress-blind word-level
    features tell the two forms apart? If yes, the pair carries a confound."""
    feats = [f for f in features if f in rows.columns]
    return {"features": feats, **grouped_cv(rows, feats, n_splits=n_splits)}

"""Loading and validating the minimal-pair inventory, and planning the synthesis grid."""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pandas as pd

from .phonemes import build_sentence, check_stress_mark_placement, primary_stress, segments, strip_syllables

PAIR_COLUMNS = ["set_id", "form", "orth_marked", "orth_standard", "gloss", "pos", "ipa", "stressed_syl"]


def load_pairs(data_dir: str | Path) -> pd.DataFrame:
    frames = []
    for path in sorted(Path(data_dir).glob("pairs_*.csv")):
        df = pd.read_csv(path, dtype={"stressed_syl": int})
        missing = set(PAIR_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        df["lang"] = path.stem.split("_", 1)[1]
        frames.append(df)
    pairs = pd.concat(frames, ignore_index=True)
    validate_pairs(pairs)
    pairs["segments"] = pairs.ipa.map(segments)
    pairs["n_segments"] = pairs.segments.str.len()
    # orthography distinguishes the forms only if their standard spellings differ
    pairs["orth_distinct"] = pairs.groupby("set_id").orth_standard.transform(lambda s: s.nunique() == len(s))
    # do the two forms differ in segments (not only in stress)? e.g. EN vowel reduction, IT mid vowels
    pairs["segmental_diff"] = pairs.groupby("set_id").segments.transform(lambda s: s.nunique() > 1)
    return pairs


def validate_pairs(pairs: pd.DataFrame) -> None:
    errors = []
    for r in pairs.itertuples():
        try:
            check_stress_mark_placement(r.ipa)
            if primary_stress(r.ipa) != r.stressed_syl:
                errors.append(f"{r.set_id}{r.form}: stressed_syl={r.stressed_syl} but IPA {r.ipa!r} stresses {primary_stress(r.ipa)}")
        except ValueError as e:
            errors.append(f"{r.set_id}{r.form}: {e}")
    dup = pairs[pairs.duplicated(["set_id", "form"])]
    errors += [f"duplicate {r.set_id}{r.form}" for r in dup.itertuples()]
    for set_id, g in pairs.groupby("set_id"):
        if len(g) < 2:
            errors.append(f"{set_id}: needs at least two forms")
        if g.stressed_syl.nunique() != len(g):
            errors.append(f"{set_id}: two forms with the same stressed syllable")
    if errors:
        raise ValueError("invalid pair inventory:\n  " + "\n  ".join(errors))


def load_carriers(data_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "carriers.csv")


def plan_items(pairs: pd.DataFrame, carriers: pd.DataFrame, voices: dict, speeds: dict) -> pd.DataFrame:
    """Full factorial grid: every form x carrier x voice x speed of its language."""
    rows = []
    for p in pairs.itertuples():
        for c, voice, speed in product(carriers[carriers.lang == p.lang].itertuples(), voices[p.lang], speeds[p.lang]):
            sentence, spans, word = build_sentence(c.ipa_template, p.ipa)
            item_id = f"{p.set_id}{p.form}_{c.carrier_id}_{voice}_s{round(speed * 100):03d}"
            rows.append({
                "item_id": item_id, "lang": p.lang, "set_id": p.set_id, "form": p.form,
                "base_form": p.form, "donor_form": None, "condition": "orig",
                "orth_marked": p.orth_marked, "gloss": p.gloss, "stressed_syl": p.stressed_syl,
                "orth_distinct": bool(p.orth_distinct), "segmental_diff": bool(p.segmental_diff),
                "carrier_id": c.carrier_id, "position": c.position, "voice": voice, "speed": speed,
                "word_ipa": strip_syllables(p.ipa), "sentence_ps": sentence,
                "word_chars": list(word),
                "syllable_chars": {s.syllable: [s.start, s.end, s.nucleus_start, s.nucleus_end] for s in spans},
            })
    return pd.DataFrame(rows)


def read_jsonl(path: str | Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def write_jsonl(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in df.to_dict(orient="records"):
            f.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(o):
    import numpy as np

    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def nuclei_of(item: dict | pd.Series) -> dict[int, tuple[float, float]]:
    """{syllable: (t0, t1)} from a manifest record (JSON turns int keys into strings)."""
    return {int(k): tuple(v) for k, v in item["nuclei"].items()}

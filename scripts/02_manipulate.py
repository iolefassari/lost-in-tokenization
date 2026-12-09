"""Cue-transplant stimuli (Fry-style): base segments + donor F0 / durations / intensity.

For every (set, carrier, voice, speed) and every ordered pair of forms
(base, donor), writes one stimulus per condition to audio/manip/ and the
manifest items_manip.jsonl. ``resynth`` is made once per base token.
"""
import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from lostintok.alignment import KOKORO_SR
from lostintok.audio import load_config, load_wav, save_wav
from lostintok.data import read_jsonl, write_jsonl
from lostintok.manipulate import CONDITIONS, SegmentMismatch, transplant


def remap(rec: dict, tr) -> dict:
    to_out = lambda iv: [float(tr.to_output_time(iv[0])), float(tr.to_output_time(iv[1]))]
    edges = tr.out_edges
    return {
        "word": to_out(rec["word"]),
        "syllables": {s: to_out(iv) for s, iv in rec["syllables"].items()},
        "nuclei": {s: to_out(iv) for s, iv in rec["nuclei"].items()},
        "segments": [[seg[0], float(edges[i]), float(edges[i + 1])] for i, seg in enumerate(rec["segments"])],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run", default="runs/v1")
    args = ap.parse_args()

    cfg = load_config(args.config)["manipulation"]
    run = Path(args.run)
    items = read_jsonl(run / "items.jsonl")
    out, skipped = [], []
    groups = items.groupby(["set_id", "carrier_id", "voice", "speed"])
    for _, g in tqdm(groups, desc="transplant"):
        recs = {r["form"]: r for r in g.to_dict(orient="records")}
        wavs = {f: load_wav(run / r["path"], KOKORO_SR) for f, r in recs.items()}
        for base, b in recs.items():
            plans = [("resynth", None)] if "resynth" in cfg["conditions"] else []
            plans += [(c, d) for d in recs if d != base for c in cfg["conditions"] if c != "resynth"]
            for cond, donor in plans:
                d = recs[donor] if donor else b
                try:
                    tr = transplant(wavs[base], b["segments"], wavs[donor or base], d["segments"], CONDITIONS[cond],
                                    KOKORO_SR, cfg["pitch_floor"], cfg["pitch_ceiling"], cfg["max_gain_db"])
                except (SegmentMismatch, ValueError) as e:
                    skipped.append({"base": b["item_id"], "donor": donor, "condition": cond, "error": str(e)})
                    continue
                item_id = f"{b['item_id']}__{cond}" + (f"_from{donor}" if donor else "")
                rel = f"audio/manip/{item_id}.wav"
                save_wav(run / rel, tr.wav, KOKORO_SR)
                rec = {**b, **remap(b, tr), "item_id": item_id, "path": rel, "condition": cond,
                       "base_form": base, "donor_form": donor, "duration_s": len(tr.wav) / KOKORO_SR}
                out.append(rec)

    write_jsonl(pd.DataFrame(out), run / "items_manip.jsonl")
    print(f"wrote {len(out)} stimuli; skipped {len(skipped)}")
    if skipped:
        pd.DataFrame(skipped).to_csv(run / "manip_skipped.csv", index=False)


if __name__ == "__main__":
    main()

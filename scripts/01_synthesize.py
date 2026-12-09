"""Synthesize every form x carrier x voice x speed with Kokoro, straight from IPA.

Writes runs/<name>/audio/orig/*.wav and runs/<name>/items.jsonl, where each
record carries the alignment we get for free from Kokoro's predicted durations:
syllable nuclei, word interval and the segment partition used by the transplant.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from lostintok.alignment import KOKORO_SR, char_times, segment_intervals, span_time
from lostintok.audio import load_config, save_wav
from lostintok.data import load_carriers, load_pairs, plan_items, write_jsonl
from lostintok.synth import KokoroSynth


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--data", default="data")
    ap.add_argument("--run", default="runs/v1")
    ap.add_argument("--limit", type=int, default=None, help="only the first N items (smoke test)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    pairs = load_pairs(args.data)
    items = plan_items(pairs, load_carriers(args.data), cfg["tts"]["voices"], cfg["tts"]["speeds"])
    if args.limit:
        items = items.head(args.limit)
    print(f"{len(items)} items ({items.lang.value_counts().to_dict()})")

    tts = KokoroSynth(cfg["tts"]["repo_id"])
    run = Path(args.run)
    records = []
    for it in tqdm(items.to_dict(orient="records"), desc="synth"):
        wav, pred_dur = tts(it["sentence_ps"], it["voice"], it["speed"])
        times = char_times(it["sentence_ps"], pred_dur)
        total = len(wav) / KOKORO_SR
        rel = f"audio/orig/{it['item_id']}.wav"
        save_wav(run / rel, wav, KOKORO_SR)
        it.update({
            "path": rel,
            "duration_s": total,
            "word": span_time(times, *it["word_chars"]),
            "syllables": {s: span_time(times, a, b) for s, (a, b, _, _) in it["syllable_chars"].items()},
            "nuclei": {s: span_time(times, na, nb) for s, (_, _, na, nb) in it["syllable_chars"].items()},
            "segments": [[c, a, min(b, total)] for c, a, b in segment_intervals(it["sentence_ps"], times, total)],
            "peak": float(np.abs(wav).max()),
        })
        records.append(it)

    import pandas as pd
    write_jsonl(pd.DataFrame(records), run / "items.jsonl")
    print(f"wrote {len(records)} items to {run / 'items.jsonl'}")


if __name__ == "__main__":
    main()

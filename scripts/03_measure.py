"""Measure stress correlates on the original audio and after each codec round trip.

For each token and each condition (codec 'none' = original audio, otherwise
codec x number of codebooks) we measure every syllable nucleus of the target
word (duration, F0, intensity) and crude word-level features for the
surface-cue baseline. Time intervals come from the synthesis alignment: the
codecs are frame-synchronous and preserve timing, which is also why duration
cannot be lost by a codec in this design (see README, limitations).
"""
import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from lostintok.acoustics import Tracks, spectral_centroid
from lostintok.alignment import KOKORO_SR
from lostintok.audio import load_config, load_wav, save_wav
from lostintok.codecs import load_codec
from lostintok.data import nuclei_of, read_jsonl


def measure(wav, rec, sr, codec="none", k=0, kbps=float("nan")):
    tr = Tracks(wav, sr)
    key = {"item_id": rec["item_id"], "codec": codec, "k": k, "kbps": kbps}
    syl = [{**key, "syllable": s, **tr.nucleus(a, b)} for s, (a, b) in nuclei_of(rec).items()]
    word = {**key, **tr.word(*rec["word"]), "word_centroid_hz": spectral_centroid(wav, sr, *rec["word"])}
    return syl, word


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run", default="runs/v1")
    ap.add_argument("--codecs", default="encodec,dac,mimi")
    ap.add_argument("--no-manip", action="store_true", help="skip the transplant stimuli")
    ap.add_argument("--save-audio", type=int, default=12, help="keep codec reconstructions of the first N original items, for listening")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run = Path(args.run)
    sets = {"orig": read_jsonl(run / "items.jsonl")}
    if not args.no_manip and (run / "items_manip.jsonl").exists():
        sets["manip"] = read_jsonl(run / "items_manip.jsonl")

    syl_rows, word_rows = [], []
    for name, items in sets.items():
        for rec in tqdm(items.to_dict(orient="records"), desc=f"measure {name}"):
            s, w = measure(load_wav(run / rec["path"], KOKORO_SR), rec, KOKORO_SR)
            syl_rows += s
            word_rows.append(w)

    for cname in [c for c in args.codecs.split(",") if c]:
        ccfg = cfg["codecs"][cname]
        codec = load_codec(cname, ccfg["repo_id"])
        assert codec.sampling_rate == KOKORO_SR, f"{cname} runs at {codec.sampling_rate} Hz"
        for name, items in sets.items():
            levels = ccfg["decode_levels"] if name == "orig" else ccfg["manip_levels"]
            for i, rec in enumerate(tqdm(items.to_dict(orient="records"), desc=f"{cname} {name}")):
                enc = codec.encode(load_wav(run / rec["path"], KOKORO_SR))
                for k in levels:
                    y = codec.decode(enc, k)
                    s, w = measure(y, rec, KOKORO_SR, cname, k, codec.kbps(k))
                    syl_rows += s
                    word_rows.append(w)
                    if name == "orig" and i < args.save_audio:
                        save_wav(run / f"audio/codec/{cname}_k{k:02d}/{rec['item_id']}.wav", y, KOKORO_SR)
        del codec

    pd.DataFrame(syl_rows).to_csv(run / "measures_syl.csv", index=False)
    pd.DataFrame(word_rows).to_csv(run / "measures_word.csv", index=False)
    print(f"{len(syl_rows)} syllable rows, {len(word_rows)} word rows -> {run}")


if __name__ == "__main__":
    main()

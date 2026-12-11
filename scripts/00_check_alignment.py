"""How far are the stored phoneme boundaries from what is in the audio?

Two checks on a sample of the original (unmanipulated) tokens of a run:

1. Where a voiceless consonant meets a voiced sound, the stored boundary is compared with the nearest
   start or stop of voicing found by Praat. Negative values mean that the audio is early.
2. The windows of the syllable nuclei of the target word are moved earlier and later; the share of
   voiced frames and the level inside them say where the vowels really are.

With the correction in ``lostintok.alignment`` both should point to zero. On a run made before the
correction (v1) they point to about -50 ms.

    python scripts/00_check_alignment.py --run runs/v2
    python scripts/00_check_alignment.py --run runs/v2 --manifest items_manip.jsonl   # cue-transplant stimuli

For the cue-transplant stimuli the boundaries have been moved by the manipulation (the durations of
another token are imposed), so this also checks that they were moved to the right place. Results are
given per condition.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lostintok.data import read_jsonl  # noqa: E402

VOICELESS = set("ptkfsʃʧθhʦ")
NOT_SOUNDS = set(" ,.?!ː") | {"<lead>", "<tail>"}
SEARCH_S = 0.15
SHIFTS = np.round(np.arange(-0.100, 0.1001, 0.025), 3)


def transitions(segments):
    """(kind, stored time) for every voiceless-voiced and voiced-voiceless boundary inside words."""
    for (a, _, _), (b, start, _) in zip(segments[:-1], segments[1:]):
        if a in NOT_SOUNDS or b in NOT_SOUNDS or (a in VOICELESS) == (b in VOICELESS):
            continue
        yield ("voicing starts" if a in VOICELESS else "voicing stops"), float(start)


def main(argv=None):
    import parselmouth

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", default="items.jsonl", help="items.jsonl (original tokens) or items_manip.jsonl")
    ap.add_argument("--n", type=int, default=300, help="number of tokens to check")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    run = Path(args.run)
    items = read_jsonl(run / args.manifest)
    if "condition" not in items.columns:
        items["condition"] = "orig"
    items = items.sample(min(args.n, len(items)), random_state=args.seed)
    by = ["lang"] if items.condition.nunique() == 1 else ["lang", "condition"]
    suffix = "" if args.manifest == "items.jsonl" else "_" + Path(args.manifest).stem.replace("items_", "")

    errors, windows = [], []
    for it in items.to_dict(orient="records"):
        wav, sr = sf.read(run / it["path"], dtype="float64")
        snd = parselmouth.Sound(wav, sr)
        pitch = snd.to_pitch_ac(time_step=0.005, pitch_floor=75.0, pitch_ceiling=600.0)
        voiced, ft = pitch.selected_array["frequency"] > 0, pitch.xs()
        intensity = snd.to_intensity(minimum_pitch=100.0, time_step=0.005)
        db, it_t = intensity.values[0], intensity.xs()
        found = {"voicing starts": ft[1:][voiced[1:] & ~voiced[:-1]], "voicing stops": ft[1:][~voiced[1:] & voiced[:-1]]}
        for kind, stored in transitions(it["segments"]):
            if len(found[kind]):
                error = float(found[kind][np.argmin(np.abs(found[kind] - stored))] - stored)
                if abs(error) < SEARCH_S:
                    errors.append({"lang": it["lang"], "condition": it["condition"], "voice": it["voice"],
                                   "kind": kind, "error_s": error})
        for a, b in it["nuclei"].values():
            for shift in SHIFTS:
                in_f, in_i = (ft >= a + shift) & (ft < b + shift), (it_t >= a + shift) & (it_t < b + shift)
                if in_f.any() and in_i.any():
                    windows.append({"lang": it["lang"], "condition": it["condition"], "shift_s": shift,
                                    "voiced_share": voiced[in_f].mean(),
                                    "level_db_below_peak": db.max() - db[in_i].mean()})
    errors, windows = pd.DataFrame(errors), pd.DataFrame(windows)
    by_kind = errors.groupby(by + ["kind"]).error_s.agg(n="size", median="median").round(4).reset_index()
    by_shift = windows.groupby(by + ["shift_s"])[["voiced_share", "level_db_below_peak"]].mean().round(3).reset_index()
    out = run / "results"
    out.mkdir(parents=True, exist_ok=True)
    by_kind.to_csv(out / f"alignment_check{suffix}.csv", index=False)
    by_shift.to_csv(out / f"alignment_check_windows{suffix}.csv", index=False)

    print(f"{len(items)} tokens\n\n1. Voicing against the stored boundaries (seconds; negative = the audio is early)")
    print(by_kind.to_string(index=False))
    print("\n2. Nucleus windows moved earlier (-) or later (+): share of voiced frames, level below the peak (dB)")
    print(by_shift.to_string(index=False))
    best = by_shift.loc[by_shift.groupby(by).voiced_share.idxmax()].set_index(by).shift_s
    median = errors.error_s.median()
    print(f"\nmedian error {median * 1000:+.0f} ms; nuclei are most voiced at a shift of "
          + ", ".join(f"{int(round(s * 1000)):+d} ms ({' '.join(key) if isinstance(key, tuple) else key})"
                      for key, s in best.items()))
    if abs(median) > 0.02:
        print("The stored boundaries are off by more than 20 ms: this run was made without the correction.")


if __name__ == "__main__":
    main()

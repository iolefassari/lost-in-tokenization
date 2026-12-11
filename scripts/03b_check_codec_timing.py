"""Do the codecs keep the speech where it was in time?

The measurements after a codec round trip use the time intervals of the original audio. That is right
only if the reconstruction is not shifted. ``03_measure.py`` keeps the reconstructions of the first
tokens at every number of codebooks (``<run>/audio/codec/``); here each one is compared with its
original through the amplitude envelope, and the shift is reported per codec and number of codebooks.

    python scripts/03b_check_codec_timing.py --run runs/v2

Writes ``<run>/results/codec_timing.csv``. A median shift beyond ``--tolerance-ms`` is flagged.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lostintok.alignment import KOKORO_SR, envelope_lag  # noqa: E402
from lostintok.audio import load_wav  # noqa: E402
from lostintok.data import read_jsonl  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--tolerance-ms", type=float, default=10.0)
    args = ap.parse_args(argv)
    run = Path(args.run)
    originals = {r.item_id: run / r.path for r in read_jsonl(run / "items.jsonl").itertuples()}

    rows = []
    for folder in sorted((run / "audio" / "codec").glob("*_k*")):
        codec, k = folder.name.rsplit("_k", 1)
        for path in sorted(folder.glob("*.wav")):
            if path.stem not in originals:
                continue
            lag = envelope_lag(load_wav(originals[path.stem], KOKORO_SR), load_wav(path, KOKORO_SR), KOKORO_SR)
            rows.append({"codec": codec, "k": int(k), "item_id": path.stem, "lag_ms": 1000 * lag})
    if not rows:
        raise SystemExit(f"no reconstructions found in {run / 'audio' / 'codec'}: run 03_measure.py first")
    table = pd.DataFrame(rows)
    summary = (table.groupby(["codec", "k"]).lag_ms.agg(n="size", median_ms="median", min_ms="min", max_ms="max")
               .round(1).reset_index())
    summary["within_tolerance"] = summary.median_ms.abs() <= args.tolerance_ms
    out = run / "results"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "codec_timing.csv", index=False)
    print("Shift of the reconstruction with respect to the original (ms; positive = the reconstruction is late)")
    print(summary.to_string(index=False))
    late = summary[~summary.within_tolerance]
    if len(late):
        print(f"\n{len(late)} conditions are shifted by more than {args.tolerance_ms:g} ms: the measurements on these "
              "reconstructions use windows that are off by that much.")
    else:
        print(f"\nEvery condition is within {args.tolerance_ms:g} ms.")


if __name__ == "__main__":
    main()

"""Linear probes on codec codes: in which RVQ codebook does lexical stress live?

Encodes every original token with each codec and probes, per language,
(a) each codebook alone and (b) growing prefixes of codebooks, on all contrasts and on
the contrasts that differ only in stress. A positive control (voice identity from the
same vectors) checks that each codec's vectors carry information, and a test sound checks
that they are read at the right time (codec_frames.csv).
Outputs runs/<name>/results/probes.csv, probe_controls.csv, codec_frames.csv and fig_probes.png.
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lostintok.alignment import KOKORO_SR
from lostintok.analysis import contrast_index
from lostintok.audio import load_config, load_wav
from lostintok.codecs import ONSET_ERROR_S, ONSET_TOLERANCE_S, burst_onset_offset, load_codec
from lostintok.data import load_pairs, nuclei_of, read_jsonl
from lostintok.probes import run_control_probes, run_probes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--data", default="data")
    ap.add_argument("--run", default="runs/v1")
    ap.add_argument("--codecs", default="encodec,dac,mimi")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pcfg = cfg["probes"]
    run = Path(args.run)
    out = run / "results"
    out.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(run / "items.jsonl")
    index = contrast_index(items, load_pairs(args.data)).merge(items[["item_id", "lang"]], on="item_id")
    nuclei = {r["item_id"]: nuclei_of(r) for r in items.to_dict(orient="records")}

    results, controls, timing = [], [], []
    for cname in [c for c in args.codecs.split(",") if c]:
        codec = load_codec(cname, cfg["codecs"][cname]["repo_id"])
        # self-test of the time axis: the codes must react to a sound in the frame where the sound starts
        offset = burst_onset_offset(codec)
        frame = 1 / codec.frame_rate
        expected = abs(offset) <= max(frame, ONSET_TOLERANCE_S)
        print(f"{cname}: {codec.frame_rate:g} code frames per second, {codec.kbps(1):.3f} kbps per codebook; "
              f"the codes react {1000 * offset:+.0f} ms from the start of a test sound (one frame is "
              f"{1000 * frame:.0f} ms)" + ("" if expected else "  <-- more than expected: look at this before the probes"))
        timing.append({"codec": cname, "frame_rate": codec.frame_rate, "frame_ms": 1000 * frame,
                       "onset_offset_ms": 1000 * offset, "as_expected": expected})
        if not abs(offset) <= ONSET_ERROR_S:
            raise RuntimeError(f"{cname}: the codes react {1000 * offset:+.0f} ms from the start of a test sound: "
                               "time intervals are not mapped to the right code frames")
        encoded = {r.item_id: codec.encode(load_wav(run / r.path, KOKORO_SR))
                   for r in tqdm(items.itertuples(), total=len(items), desc=f"encode {cname}")}
        for lang, rows in index.groupby("lang"):
            # segments_identical: contrasts that differ only in stress, so the probe cannot rely on
            # vowel quality (English reduction, Italian open/close mid vowels)
            for subset, sub in [("all", rows), ("segments_identical", rows[rows.seg_identical])]:
                res = run_probes(codec, encoded, sub.reset_index(drop=True), nuclei, pcfg["level_indices"],
                                 pcfg["prefix_counts"], n_splits=pcfg["n_splits"], C=pcfg["C"])
                results.append(res.assign(lang=lang, subset=subset))
                print(res.assign(lang=lang, subset=subset).round(3).to_string(index=False))
        for lang, its in items.groupby("lang"):
            ctrl = run_control_probes(codec, encoded, its, pcfg.get("control_levels", [0, 7]),
                                      pcfg.get("control_prefixes", [1, 8, 32]), n_splits=pcfg["n_splits"], C=pcfg["C"])
            controls.append(ctrl.assign(lang=lang))
            print("positive control (voice identity):")
            print(ctrl.assign(lang=lang).round(3).to_string(index=False))
        del codec, encoded

    res = pd.concat(results, ignore_index=True)
    res.to_csv(out / "probes.csv", index=False)
    pd.concat(controls, ignore_index=True).to_csv(out / "probe_controls.csv", index=False)
    pd.DataFrame(timing).round(2).to_csv(out / "codec_frames.csv", index=False)
    plot(res, out / "fig_probes.png")


def plot(res: pd.DataFrame, path: Path):
    langs = sorted(res.lang.unique())
    fig, axes = plt.subplots(2, len(langs), figsize=(5 * len(langs), 6.4), sharey=True, squeeze=False)
    for j, lang in enumerate(langs):
        for i, mode in enumerate(["level", "prefix"]):
            ax = axes[i][j]
            sel = res[(res.lang == lang) & (res["mode"] == mode)]
            for i_c, (codec, g) in enumerate(sel.groupby("codec")):
                for subset, style in [("all", "-"), ("segments_identical", "--")]:
                    h = g[g.subset == subset].sort_values("k") if "subset" in g else g.sort_values("k")
                    if len(h) == 0:
                        continue
                    x = h.k + 1 if mode == "level" else h.k  # show codebooks 1-based
                    ax.plot(x, h.bal_acc, style, marker="o", color=f"C{i_c}", markersize=4,
                            label=codec if subset == "all" else f"{codec} (stress-only contrasts)")
            ax.axhline(0.5, color="0.7", lw=0.8)
            ax.set_xscale("log", base=2)
            ax.set_title(f"{ {'it': 'Italian', 'en': 'English'}.get(lang, lang)}: "
                         + ("single codebook" if mode == "level" else "first k codebooks"))
            ax.set_xlabel("codebook index" if mode == "level" else "number of codebooks")
        axes[0][j].legend(frameon=False, fontsize=8)
    for i in range(2):
        axes[i][0].set_ylabel("probe balanced accuracy\n(unseen words)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

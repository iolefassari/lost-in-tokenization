"""Does the stress contrast survive tokenization? Tables and figures for the README.

Outputs in runs/<name>/results/:
  surface_baseline.csv  stress-blind word features vs. chance (confound check)
  cue_auc.csv           single-cue AUC per language x codec x codebooks
  classifier.csv        leave-words-out accuracy of a logistic classifier on cue differences
  transfer.csv          classifier trained on original audio, tested after the codec
  transplant.csv        which cue does the classifier follow? (cue-transplant stimuli)
  fig_survival.png, fig_transplant.png
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lostintok.acoustics import CUES
from lostintok.analysis import contrast_rows, cue_auc, donor_following, grouped_cv, grouped_transfer, surface_baseline
from lostintok.codecs import nominal_kbps
from lostintok.data import load_pairs, read_jsonl

FEATURES = {
    "all_cues": [f"d_{c}" for c in CUES],
    # duration is preserved by construction (time-aligned codecs, alignment from synthesis),
    # so the informative question is about the spectral/pitch cues
    "f0_int": ["d_f0_mean_st", "d_f0_max_st", "d_int_db"],
}
META = ["item_id", "lang", "set_id", "form", "base_form", "donor_form", "condition", "carrier_id",
        "position", "voice", "speed"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--run", default="runs/v1")
    args = ap.parse_args()

    run = Path(args.run)
    out = run / "results"
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(args.data)
    items = read_jsonl(run / "items.jsonl")
    if (run / "items_manip.jsonl").exists():
        items = pd.concat([items, read_jsonl(run / "items_manip.jsonl")], ignore_index=True)
    items = items[META]
    syl = pd.read_csv(run / "measures_syl.csv").drop(columns=["kbps"])
    word = pd.read_csv(run / "measures_word.csv")
    # Bitrates are recomputed from the codec and the number of codebooks, not read from the measurements:
    # runs measured before 12 December 2026 stored a wrong bitrate for DAC (see lostintok.codecs.NOMINAL)
    kbps = word[["codec", "k"]].drop_duplicates()
    kbps["kbps"] = [float("nan") if c == "none" else nominal_kbps(c, k) for c, k in zip(kbps.codec, kbps.k)]

    rows = contrast_rows(items, syl, pairs)
    rows = rows.merge(word.drop(columns=["kbps"]), on=["item_id", "codec", "k"], how="left")
    rows = rows.merge(kbps, on=["codec", "k"], how="left")
    rows.to_csv(out / "contrast_rows.csv", index=False)

    natural = rows[rows.condition == "orig"]
    subsets = {"all": lambda d: d, "segments_identical": lambda d: d[d.seg_identical.astype(bool)]}

    # 1. surface-cue baseline on the original audio
    res = []
    for lang, g in natural[natural.codec == "none"].groupby("lang"):
        for sname, f in subsets.items():
            res.append({"lang": lang, "subset": sname, **surface_baseline(f(g))})
    pd.DataFrame(res).to_csv(out / "surface_baseline.csv", index=False)

    # 2-4. survival: single cues, classifier, transfer from original audio
    auc, clf, tr = [], [], []
    for (lang, codec, k), g in natural.groupby(["lang", "codec", "k"]):
        key = {"lang": lang, "codec": codec, "k": k, "kbps": g.kbps.iloc[0]}
        auc.append({**key, **cue_auc(g)})
        for sname, f in subsets.items():
            for fname, feats in FEATURES.items():
                clf.append({**key, "subset": sname, "features": fname, **grouped_cv(f(g), feats)})
                if codec != "none":
                    src = natural[(natural.lang == lang) & (natural.codec == "none")]
                    tr.append({**key, "subset": sname, "features": fname, **grouped_transfer(f(src), f(g), feats)})
    pd.DataFrame(auc).to_csv(out / "cue_auc.csv", index=False)
    clf = pd.DataFrame(clf)
    clf.to_csv(out / "classifier.csv", index=False)
    pd.DataFrame(tr).to_csv(out / "transfer.csv", index=False)

    # 5. cue transplant: does the classifier side with the donor's cues?
    manip = rows[rows.condition != "orig"]
    if len(manip):
        tp = []
        for (lang, codec, k), g in manip.groupby(["lang", "codec", "k"]):
            train = natural[(natural.lang == lang) & (natural.codec == "none")]
            r = donor_following(train, g, FEATURES["all_cues"])
            tp.append(r.assign(lang=lang, codec=codec, k=k))
        tp = pd.concat(tp, ignore_index=True)
        tp.to_csv(out / "transplant.csv", index=False)
        plot_transplant(tp, out / "fig_transplant.png")

    # how often F0 is measurable at all after each codec: a reconstruction without pitch
    # gives NaN F0 differences, and those tokens silently drop out of the classifiers
    cov = (natural.assign(f0_measurable=natural.d_f0_mean_st.notna())
           .groupby(["lang", "codec", "k"]).f0_measurable.mean().reset_index())
    cov.to_csv(out / "f0_coverage.csv", index=False)
    plot_survival(clf, cov, out / "fig_survival.png")
    print(pd.read_csv(out / "surface_baseline.csv").to_string(index=False))
    print(clf[(clf.subset == "all") & (clf.features == "f0_int")].round(3).to_string(index=False))


def plot_survival(clf: pd.DataFrame, cov: pd.DataFrame, path: Path, min_coverage: float = 0.5):
    d = clf[(clf.subset == "all") & (clf.features == "f0_int")].merge(cov, on=["lang", "codec", "k"], how="left")
    langs = sorted(d.lang.unique())
    fig, axes = plt.subplots(1, len(langs), figsize=(5 * len(langs), 3.6), sharey=True, squeeze=False)
    for ax, lang in zip(axes[0], langs):
        g = d[d.lang == lang]
        ref = g[g.codec == "none"].bal_acc
        if len(ref):
            ax.axhline(ref.iloc[0], color="0.3", ls="--", lw=1, label="original audio")
        for codec, h in g[g.codec != "none"].groupby("codec"):
            h = h.sort_values("kbps")
            h = h[h.f0_measurable >= min_coverage]  # too few tokens with measurable F0: not shown
            ax.plot(h.kbps, h.bal_acc, marker="o", label=codec)
        hidden = g[(g.codec != "none") & (g.f0_measurable < min_coverage)]
        if len(hidden):
            note = "; ".join(f"{r.codec}, {r.k} codebook{'s' if r.k > 1 else ''}: F0 measurable on "
                             f"{r.f0_measurable:.0%} of tokens" for r in hidden.itertuples())
            ax.text(0.02, 0.03, "not shown: " + note, transform=ax.transAxes, fontsize=7, color="0.35")
        ax.axhline(0.5, color="0.7", lw=0.8)
        ax.set_xscale("log")
        ax.set_title({"it": "Italian", "en": "English"}.get(lang, lang))
        ax.set_xlabel("bitrate (kbps)")
    axes[0][0].set_ylabel("balanced accuracy\n(F0 + intensity cues, unseen words)")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_transplant(tp: pd.DataFrame, path: Path):
    d = tp.dropna(subset=["follows_donor"])
    langs = sorted(d.lang.unique())
    fig, axes = plt.subplots(1, len(langs), figsize=(5 * len(langs), 3.6), sharey=True, squeeze=False)
    for ax, lang in zip(axes[0], langs):
        g = d[d.lang == lang].pivot_table(index="condition", columns="codec", values="follows_donor")
        g = g.reindex([c for c in ["f0", "dur", "int", "all"] if c in g.index])
        g.plot.bar(ax=ax, rot=0, width=0.8)
        ax.axhline(0.5, color="0.5", lw=0.8)
        ax.set_title({"it": "Italian", "en": "English"}.get(lang, lang))
        ax.set_xlabel("transplanted cue")
    axes[0][0].set_ylabel("share of responses\nfollowing the donor")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

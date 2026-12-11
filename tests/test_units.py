import numpy as np
import pytest

from lostintok.acoustics import Tracks
from lostintok.alignment import KOKORO_SR, LEAD_S, char_times, envelope_lag, segment_intervals, span_time
from lostintok.data import load_carriers, load_pairs, plan_items
from lostintok.manipulate import CONDITIONS, SegmentMismatch, transplant
from lostintok.phonemes import build_sentence, check_stress_mark_placement, parse_syllables, primary_stress, segments
from toy import toy_synth


def test_syllables_and_stress():
    sy = parse_syllables("an.kˈo.ra")
    assert [s.stress for s in sy] == [0, 1, 0]
    assert primary_stress("ˈan.ko.ra") == 1
    assert segments("an.kˈo.ra") == segments("ˈan.ko.ra") == "ankora"
    with pytest.raises(ValueError):
        check_stress_mark_placement("ˈkan.to")  # mark before a consonant


def test_build_sentence_spans():
    s, spans, word = build_sentence("dˈiko {w} di nuˈɔvo.", "an.kˈo.ra")
    assert s == "dˈiko ankˈora di nuˈɔvo."
    assert s[word[0]:word[1]] == "ankˈora"
    assert s[spans[1].nucleus_start:spans[1].nucleus_end] == "ˈo"
    assert s[spans[0].nucleus_start:spans[0].nucleus_end] == "a"


def test_inventory_is_valid():
    pairs = load_pairs("data")
    assert set(pairs.lang) == {"it", "en"}
    # every set can be used for cue transplant (same number of segments across forms)
    assert (pairs.groupby("set_id").n_segments.nunique() == 1).all()
    items = plan_items(pairs, load_carriers("data"), {"it": ["v"], "en": ["v"]}, {"it": [1.0], "en": [1.0]})
    assert items.item_id.is_unique


def test_alignment_matches_toy_durations():
    ps = "dˈiko ankˈora di nuˈɔvo."
    wav, dur = toy_synth(ps)
    t = char_times(ps, dur)
    assert t.shape == (len(ps), 2)
    assert np.isclose(t[-1, 1] + dur[-1] * 0.025 + LEAD_S, len(wav) / KOKORO_SR)
    raw = char_times(ps, dur, lead=0.0)  # the boundaries as the model predicts them
    assert np.allclose(t, raw - LEAD_S) and np.isclose(raw[0, 0], dur[0] * 0.025)
    assert char_times(ps, np.ones_like(dur)).min() == 0.0  # never before the start of the file
    segs = segment_intervals(ps, t, len(wav) / KOKORO_SR)
    n_marks = sum(c in "ˈˌ" for c in ps)
    assert len(segs) == len(ps) - n_marks + 2  # stress marks merged; + <lead> and <tail>
    with pytest.raises(ValueError):
        char_times(ps, dur[:-1])


def _pair():
    out = {}
    for form, ipa in [("A", "ˈan.ko.ra"), ("B", "an.kˈo.ra")]:
        ps, spans, _ = build_sentence("dˈiko {w} di nuˈɔvo.", ipa)
        wav, dur = toy_synth(ps)
        t = char_times(ps, dur)
        nuc = {sp.syllable: span_time(t, sp.nucleus_start, sp.nucleus_end) for sp in spans}
        out[form] = (wav, segment_intervals(ps, t, len(wav) / KOKORO_SR), nuc)
    return out


def test_toy_cues_are_measurable():
    p = _pair()
    wav, _, nuc = p["A"]
    tr = Tracks(wav, KOKORO_SR)
    s1, s2 = tr.nucleus(*nuc[1]), tr.nucleus(*nuc[2])
    assert s1["dur_ms"] > s2["dur_ms"] and s1["f0_mean_st"] > s2["f0_mean_st"] + 2 and s1["int_db"] > s2["int_db"]


def test_transplant_moves_only_the_requested_cue():
    p = _pair()
    (wa, sa, na), (wb, sb, _) = p["A"], p["B"]
    # duration transplant: output boundaries equal the donor's
    tr = transplant(wa, sa, wb, sb, CONDITIONS["dur"], KOKORO_SR)
    donor_edges = np.array([sb[0][1]] + [s[2] for s in sb])
    assert np.allclose(tr.out_edges, donor_edges, atol=1e-6)
    assert abs(len(tr.wav) / KOKORO_SR - donor_edges[-1]) < 0.02
    # F0 transplant: syllable 2 now higher than syllable 1, timing unchanged
    tr = transplant(wa, sa, wb, sb, CONDITIONS["f0"], KOKORO_SR)
    assert np.allclose(tr.out_edges, tr.base_edges)
    m = Tracks(tr.wav, KOKORO_SR)
    assert m.nucleus(*na[2])["f0_mean_st"] > m.nucleus(*na[1])["f0_mean_st"]
    # mismatch is refused
    with pytest.raises(SegmentMismatch):
        transplant(wa, sa, wb, sb[:-1], CONDITIONS["all"], KOKORO_SR)


def test_contrast_properties_are_per_contrast():
    from lostintok.analysis import contrast_properties

    props = contrast_properties(load_pairs("data"))
    assert props[("IT05", "A", "B")]["seg_identical"] and not props[("IT05", "A", "C")]["seg_identical"]
    assert props[("IT05", "A", "C")]["orth_distinct"] and not props[("IT05", "A", "B")]["orth_distinct"]
    assert props[("IT20", "A", "B")]["seg_identical"]  # sepàrati / separàti after the v0.2 review
    assert ("IT11", "A", "B") not in props              # excluded: syllable structure differs
    assert sum(v["seg_identical"] for k, v in props.items() if k[0].startswith("IT")) == 17


def test_alignment_check_finds_the_lead(tmp_path):
    """The check reads a run from disk: with the correction it finds no offset, without it about -50 ms."""
    import json
    import runpy
    import sys

    import pandas as pd
    import soundfile as sf

    words = ["ˈan.ko.ra", "an.kˈo.ra", "kˈa.pi.to", "ka.pˈi.to", "ka.pi.tˈɔ"]
    for name, lead in (("fixed", LEAD_S), ("old", 0.0)):
        run = tmp_path / name
        (run / "audio").mkdir(parents=True)
        with open(run / "items.jsonl", "w", encoding="utf-8") as f:
            for k, ipa in enumerate(words):
                ps, spans, _ = build_sentence("dˈiko {w} di nuˈɔvo.", ipa)
                wav, dur = toy_synth(ps)
                t = char_times(ps, dur, lead=lead)
                total = len(wav) / KOKORO_SR
                sf.write(run / "audio" / f"{k}.wav", wav, KOKORO_SR, subtype="PCM_16")
                f.write(json.dumps({
                    "item_id": str(k), "lang": "it", "voice": "toy", "path": f"audio/{k}.wav",
                    "nuclei": {str(sp.syllable): span_time(t, sp.nucleus_start, sp.nucleus_end) for sp in spans},
                    "segments": [[c, a, min(b, total)] for c, a, b in segment_intervals(ps, t, total)],
                }, ensure_ascii=False) + "\n")
        old_argv = sys.argv
        sys.argv = ["00_check_alignment.py", "--run", str(run)]
        try:
            runpy.run_path("scripts/00_check_alignment.py", run_name="__main__")
        finally:
            sys.argv = old_argv
        check = pd.read_csv(run / "results" / "alignment_check.csv")
        assert set(check.kind) == {"voicing starts", "voicing stops"}
        expected = 0.0 if name == "fixed" else -LEAD_S
        assert np.allclose(check["median"], expected, atol=0.02)
        windows = pd.read_csv(run / "results" / "alignment_check_windows.csv")
        best = windows.loc[windows.voiced_share.idxmax(), "shift_s"]
        assert abs(best - expected) <= 0.025


def test_envelope_lag_finds_a_shift():
    wav, _ = toy_synth("dˈiko ankˈora di nuˈɔvo.")
    shift = int(0.037 * KOKORO_SR)
    late = np.concatenate([np.zeros(shift, dtype=np.float32), wav])[: len(wav)]
    assert envelope_lag(wav, late) == pytest.approx(0.037, abs=0.002)
    assert envelope_lag(late, wav) == pytest.approx(-0.037, abs=0.002)
    noisy = wav + 0.01 * np.random.default_rng(0).standard_normal(len(wav)).astype(np.float32)
    assert envelope_lag(wav, noisy) == pytest.approx(0.0, abs=0.002)


def test_classifiers_survive_a_condition_without_measurable_tokens():
    """A reconstruction without pitch gives no F0 for any token: the scores are NaN, the run goes on."""
    import pandas as pd

    from lostintok.analysis import grouped_cv, grouped_transfer

    good = pd.DataFrame({"set_id": list("aabbccdd"), "label": [0, 1] * 4, "x": [-1.0, 1.0] * 4})
    empty = good.assign(x=np.nan)
    assert grouped_cv(good, ["x"])["bal_acc"] == 1.0
    res = grouped_cv(empty, ["x"])
    assert res["n"] == 0 and res["n_dropped_nan"] == 8 and np.isnan(res["bal_acc"]) and np.isnan(res["auc"])
    one_word = good[good.set_id == "a"]
    assert grouped_cv(one_word, ["x"])["n"] == 0
    assert grouped_transfer(good, good, ["x"])["bal_acc"] == 1.0
    res = grouped_transfer(good, empty, ["x"])
    assert res["n"] == 0 and np.isnan(res["bal_acc"])

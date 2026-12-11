"""End-to-end run of scripts 01-05 offline: toy synthesizer + tiny randomly initialised codecs.

This checks the plumbing (manifests, alignment, transplant, measurement,
analysis, probes), not the science: random codecs are expected to destroy the
contrast, while the original toy audio carries it perfectly.
"""
import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

import lostintok.codecs as codecs_mod
import lostintok.synth as synth_mod
from toy import toy_synth

ROOT = Path(__file__).resolve().parents[1]
KEEP = {"IT01", "IT02", "IT03", "IT05", "IT24", "EN01", "EN13", "EN15", "EN16"}


class ToyKokoro:
    def __init__(self, *a, **k):
        pass

    def __call__(self, ps, voice, speed=1.0):
        return toy_synth(ps, voice, speed)


def tiny_codec(name, repo_id=None, device=None):
    import torch
    import transformers as T

    torch.manual_seed(0)
    if name == "encodec":
        cfg = T.EncodecConfig(sampling_rate=24000, target_bandwidths=[1.5, 3.0, 6.0, 12.0, 24.0], num_filters=8,
                              hidden_size=16, codebook_dim=16, num_lstm_layers=1)
        return codecs_mod.EncodecCodec(T.EncodecModel(cfg), "cpu")
    if name == "dac":
        cfg = T.DacConfig(sampling_rate=24000, hop_length=320, downsampling_ratios=[2, 4, 5, 8],
                          upsampling_ratios=[8, 5, 4, 2], encoder_hidden_size=8, decoder_hidden_size=32,
                          hidden_size=64, n_codebooks=32, codebook_dim=8)
        return codecs_mod.DacCodec(T.DacModel(cfg), "cpu")
    cfg = T.MimiConfig(hidden_size=64, upsample_groups=64, num_filters=8, num_hidden_layers=1, num_attention_heads=4,
                       num_key_value_heads=4, head_dim=16, intermediate_size=64, codebook_dim=32, num_quantizers=32,
                       vector_quantization_hidden_dimension=32, sliding_window=50)
    return codecs_mod.MimiCodec(T.MimiModel(cfg), "cpu")


def run_script(name, *args):
    old = sys.argv
    sys.argv = [name, *args]
    try:
        runpy.run_path(str(ROOT / "scripts" / name), run_name="__main__")
    finally:
        sys.argv = old


@pytest.mark.slow
def test_pipeline(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    for f in ["pairs_it.csv", "pairs_en.csv"]:
        df = pd.read_csv(ROOT / "data" / f)
        df[df.set_id.isin(KEEP)].to_csv(data / f, index=False)
    (data / "carriers.csv").write_text((ROOT / "data" / "carriers.csv").read_text(encoding="utf-8"), encoding="utf-8")

    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    cfg["tts"]["voices"] = {"it": ["f_toy", "m_toy"], "en": ["f_toy", "m_toy"]}
    cfg["tts"]["speeds"] = {"it": [1.0], "en": [1.0]}
    for c in cfg["codecs"].values():
        c["decode_levels"] = [1, 8, 32]
        c["manip_levels"] = [8]
    cfg["probes"]["level_indices"] = [0, 7]
    cfg["probes"]["prefix_counts"] = [1, 8]
    cfg["probes"]["control_levels"] = [0]
    cfg["probes"]["control_prefixes"] = [8]
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    run = tmp_path / "run"

    monkeypatch.setattr(synth_mod, "KokoroSynth", ToyKokoro)
    monkeypatch.setattr(codecs_mod, "load_codec", tiny_codec)

    common = ["--config", str(cfg_path), "--run", str(run)]
    run_script("01_synthesize.py", *common, "--data", str(data))
    run_script("02_manipulate.py", *common)
    run_script("03_measure.py", *common, "--save-audio", "2")
    run_script("04_analyze.py", "--data", str(data), "--run", str(run))
    run_script("05_probe.py", *common, "--data", str(data))

    res = run / "results"
    for f in ["surface_baseline.csv", "cue_auc.csv", "classifier.csv", "transfer.csv", "transplant.csv",
              "probes.csv", "probe_controls.csv", "f0_coverage.csv", "fig_survival.png", "fig_transplant.png", "fig_probes.png"]:
        assert (res / f).exists(), f

    clf = pd.read_csv(res / "classifier.csv")
    orig = clf[(clf.codec == "none") & (clf.subset == "all") & (clf.features == "all_cues")]
    assert (orig.bal_acc > 0.95).all(), orig  # toy stress cues are unmistakable

    ctrl = pd.read_csv(res / "probe_controls.csv")
    assert set(ctrl.codec) == {"encodec", "dac", "mimi"} and (ctrl.chance == 0.5).all()   # two toy voices
    probes = pd.read_csv(res / "probes.csv")
    assert set(probes.subset) == {"all", "segments_identical"}

    tp = pd.read_csv(res / "transplant.csv")
    clean = tp[tp.codec == "none"].set_index(["lang", "condition"])
    assert (clean.xs("all", level="condition").follows_donor > 0.9).all()   # all cues moved -> follows donor
    assert (clean.xs("resynth", level="condition").base_accuracy > 0.9).all()  # PSOLA alone changes nothing

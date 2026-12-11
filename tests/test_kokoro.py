"""Real Kokoro code path, with a small randomly initialised model (no downloads).

Checks what the pipeline relies on: KModel can be imported without misaki
(Python 3.13 / Colab), accepts a phoneme string directly, and returns one
duration per symbol plus BOS/EOS, at 600 samples per duration frame.
"""
import importlib.util

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(importlib.util.find_spec("kokoro") is None, reason="kokoro not installed")

from lostintok.alignment import KOKORO_FRAME, char_times  # noqa: E402
from lostintok.phonemes import build_sentence  # noqa: E402
from lostintok.synth import KokoroSynth, kmodel_class  # noqa: E402

SENTENCE_SYMBOLS = " .ˈːabdefgiklmnoprstuvzɔɛɡʧʤ"


def tiny_kmodel(tmp_path):
    vocab = {c: i + 1 for i, c in enumerate(SENTENCE_SYMBOLS)}
    config = {
        "vocab": vocab, "n_token": len(vocab) + 1, "hidden_dim": 512, "style_dim": 128, "n_layer": 1,
        "max_dur": 20, "dropout": 0.0, "text_encoder_kernel_size": 5, "n_mels": 80,
        "plbert": {"hidden_size": 32, "num_attention_heads": 2, "intermediate_size": 64,
                   "max_position_embeddings": 512, "num_hidden_layers": 1, "dropout": 0.0},
        # same upsampling as the real model, so one duration frame = 600 samples
        "istftnet": {"upsample_kernel_sizes": [20, 12], "upsample_rates": [10, 6], "gen_istft_hop_size": 5,
                     "gen_istft_n_fft": 20, "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                     "resblock_kernel_sizes": [3, 7, 11], "upsample_initial_channel": 512},
    }
    weights = tmp_path / "empty.pth"
    torch.save({}, weights)
    torch.manual_seed(0)
    return kmodel_class()(repo_id="hexgrad/Kokoro-82M", config=config, model=str(weights)).eval()


def test_kokoro_phoneme_input_and_alignment(tmp_path):
    model = tiny_kmodel(tmp_path)
    synth = KokoroSynth.__new__(KokoroSynth)  # skip the download in __init__
    synth.model, synth.vocab, synth.device = model, set(model.vocab), "cpu"
    synth._voices = {"tiny": torch.randn(510, 1, 256)}  # voice pack: one 256-d style vector per input length

    ps, spans, word = build_sentence("dˈiko {w} di nuˈɔvo.", "an.kˈo.ra")
    wav, pred_dur = synth(ps, "tiny")
    assert len(pred_dur) == len(ps) + 2
    assert len(wav) == int(pred_dur.sum()) * KOKORO_FRAME
    t = char_times(ps, pred_dur, lead=0.0)
    assert np.all(np.diff(t[:, 0]) > 0)
    assert np.all(np.diff(char_times(ps, pred_dur)[:, 0]) >= 0)  # moved earlier, never before zero

    with pytest.raises(ValueError, match="vocabulary"):
        synth("dˈiko ʁ.", "tiny")  # 'ʁ' is not in this vocab: refused, not silently dropped

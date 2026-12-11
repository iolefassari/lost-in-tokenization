"""The time axis of the codecs: frame rates, bitrates, and which code frames a time interval is mapped to.

Tiny randomly initialised models with the strides of the real checkpoints. The DAC configuration carries
the same stale ``hop_length`` as the file of descript/dac_24khz, which made every DAC probe read the wrong
frames until 11 December 2026.
"""
import numpy as np
import pytest

import lostintok.codecs as codecs_mod
from lostintok.codecs import FRAME_TOLERANCE, NOMINAL, burst_onset_offset, check_nominal, frames_in, nominal_kbps
from test_pipeline import tiny_codec

SR = 24_000
NAMES = ["encodec", "dac", "mimi"]


@pytest.fixture(scope="module")
def codecs():
    return {name: tiny_codec(name) for name in NAMES}


def noise(seconds, seed=0, amp=0.01):
    return (amp * np.random.default_rng(seed).standard_normal(int(seconds * SR))).astype(np.float32)


@pytest.mark.parametrize("name", NAMES)
def test_frame_rate_and_bitrate(codecs, name):
    codec = codecs[name]
    check_nominal(codec)
    assert (codec.frame_rate, codec.codebook_size) == NOMINAL[name]
    for seconds in (1.0, 2.4):
        enc = codec.encode(noise(seconds))
        assert abs(enc.codes.shape[1] - seconds * codec.frame_rate) <= FRAME_TOLERANCE
    assert codec.kbps(8) == pytest.approx(nominal_kbps(name, 8))
    assert nominal_kbps("encodec", 2) == pytest.approx(1.5) and nominal_kbps("dac", 2) == pytest.approx(1.5)
    assert nominal_kbps("dac", 32) == pytest.approx(24.0) and nominal_kbps("mimi", 8) == pytest.approx(1.1)


def test_dac_ignores_the_stale_hop_length(codecs):
    dac = codecs["dac"]
    assert dac.model.config.hop_length == 512  # what the configuration file says
    assert dac.frame_rate == 75.0              # what the model does: strides 2 * 4 * 5 * 8 = 320 samples


@pytest.mark.parametrize("name", NAMES)
def test_a_wrong_frame_rate_is_refused(codecs, name, monkeypatch):
    codec = codecs[name]
    monkeypatch.setattr(codec, "frame_rate", codec.frame_rate * 512 / 320 if name != "dac" else 24_000 / 512)
    with pytest.raises(RuntimeError, match="frame rate"):
        codec.encode(noise(2.0))
    with pytest.raises(ValueError):
        check_nominal(codec)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("mode", ["level", "prefix"])
def test_time_intervals_reach_the_right_frames(codecs, name, mode):
    """A loud burst late in a quiet clip: the frames that ``frames_in`` returns for the interval of the
    burst must be the ones that change. With a frame rate that is too low they fall before the burst."""
    codec = codecs[name]
    quiet = noise(3.0, seed=1)
    t0, t1 = 2.0, 2.4
    burst = quiet.copy()
    t = np.arange(int(t0 * SR), int(t1 * SR)) / SR
    burst[int(t0 * SR): int(t1 * SR)] += (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    def vectors(wav):
        enc = codec.encode(wav)
        return codec.level_embeddings(enc, 0) if mode == "level" else codec.prefix_embeddings(enc, 8)

    change = np.linalg.norm(vectors(burst) - vectors(quiet), axis=0)  # per frame
    n = len(change)
    inside = frames_in(t0, t1, codec.frame_rate, n)
    before = frames_in(0.2, 1.0, codec.frame_rate, n)
    assert change[inside].mean() > 5 * max(change[before].mean(), 1e-9)
    # the same interval read with the frame rate that the stale DAC configuration gave lands before the burst
    wrong = frames_in(t0, t1, codec.frame_rate * 320 / 512, n)
    assert change[wrong].mean() < 0.5 * change[inside].mean()


@pytest.mark.parametrize("name", NAMES)
def test_the_codes_react_where_the_sound_starts(codecs, name, monkeypatch):
    codec = codecs[name]
    assert abs(burst_onset_offset(codec)) <= max(1 / codec.frame_rate, codecs_mod.ONSET_TOLERANCE_S)
    # with the frame rate of the stale DAC configuration the same test is off by about a second
    monkeypatch.setattr(codecs_mod, "FRAME_TOLERANCE", 10_000)  # let the encoding through, to see the offset
    monkeypatch.setattr(codec, "frame_rate", codec.frame_rate * 320 / 512)
    assert burst_onset_offset(codec) > codecs_mod.ONSET_ERROR_S

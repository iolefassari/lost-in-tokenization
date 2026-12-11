"""Phoneme-level timing from Kokoro's predicted durations.

Kokoro predicts one duration per input symbol (plus a BOS and an EOS pad).
One duration frame is 600 samples at 24 kHz, i.e. 25 ms, and the durations
add up to the length of the audio exactly. No forced aligner is needed.

The durations are not a phonetic segmentation as they stand: in the audio
the sounds come about two frames earlier than the predicted boundaries.
Measured on the stimuli of this project (``scripts/00_check_alignment.py``),
voicing starts and stops a median 40 to 60 ms before the predicted boundary,
in every voice, and the windows of the vowel nuclei hold most voicing and
most energy when they are moved 50 to 60 ms earlier. ``LEAD_S`` applies that
correction. After it a boundary is good to about one or two frames; the last
sound before a pause is still given frames that are silent in the audio.
"""
from __future__ import annotations

import numpy as np

from .phonemes import STRESS_MARKS

KOKORO_SR = 24_000
KOKORO_FRAME = 600  # samples per duration frame
LEAD_S = 0.05       # seconds by which the audio runs ahead of the predicted boundaries


def char_times(ps: str, pred_dur, sr: int = KOKORO_SR, lead: float = LEAD_S) -> np.ndarray:
    """(n_chars, 2) array of [start, end) times in seconds for every char of ``ps``.

    The times are moved ``lead`` seconds earlier (and kept at or above zero), because the audio runs
    ahead of the predicted boundaries; ``lead=0`` gives the boundaries as the model predicts them.

    Assumes every char of ``ps`` is in Kokoro's vocabulary (check with
    ``phonemes.unknown_symbols`` before synthesis), so that
    ``len(pred_dur) == len(ps) + 2``.
    """
    pred_dur = np.asarray(pred_dur, dtype=np.int64)
    if len(pred_dur) != len(ps) + 2:
        raise ValueError(
            f"pred_dur has {len(pred_dur)} entries, expected len(ps)+2={len(ps) + 2}; "
            "some symbols were probably dropped as out-of-vocabulary"
        )
    edges = np.maximum(np.concatenate([[0], np.cumsum(pred_dur)]) * KOKORO_FRAME / sr - lead, 0.0)
    # char k (0-based) is input position k+1 (position 0 is BOS)
    return np.stack([edges[1:-2], edges[2:-1]], axis=1)


def span_time(times: np.ndarray, start: int, end: int) -> tuple[float, float]:
    """Time interval covered by chars [start, end)."""
    return float(times[start, 0]), float(times[end - 1, 1])


def segment_intervals(ps: str, times: np.ndarray, total_dur: float) -> list[tuple[str, float, float]]:
    """Partition the whole file into segments that can be matched across a minimal pair.

    Stress marks get no segment of their own: their frames are merged into the
    following symbol. A leading ``<lead>`` (silence before the first symbol) and
    a trailing ``<tail>`` segment cover the rest of the file. Two renditions of
    the same carrier whose target words have the same number of segments
    produce lists of equal length, which is what the cue-transplant code needs.
    """
    out = [("<lead>", 0.0, float(times[0, 0]))]
    pending_start = None
    for k, c in enumerate(ps):
        if c in STRESS_MARKS:
            pending_start = float(times[k, 0])
            continue
        start = pending_start if pending_start is not None else float(times[k, 0])
        pending_start = None
        out.append((c, start, float(times[k, 1])))
    out.append(("<tail>", float(times[-1, 1]), float(total_dur)))
    return out


def envelope_lag(reference: np.ndarray, other: np.ndarray, sr: int = KOKORO_SR, max_lag_s: float = 0.2,
                 step_s: float = 0.001, window_s: float = 0.005) -> float:
    """Seconds by which ``other`` is late with respect to ``reference`` (negative: early).

    The two waveforms are compared through their amplitude envelopes (RMS in short windows), so the
    estimate also works when ``other`` is a codec reconstruction whose fine structure differs from the
    original. Used to check that a codec round trip does not move the speech in time, which the
    measurements on reconstructed audio take for granted.
    """
    step, win = int(round(step_s * sr)), int(round(window_s * sr))

    def envelope(x):
        x = np.asarray(x, dtype=np.float64)
        power = np.concatenate([[0.0], np.cumsum(x ** 2)])
        starts = np.arange(0, len(x) - win + 1, step)
        e = np.sqrt((power[starts + win] - power[starts]) / win)
        return e - e.mean()

    a, b = envelope(reference), envelope(other)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    max_lag = int(round(max_lag_s / step_s))
    lags = np.arange(-max_lag, max_lag + 1)
    scores = [float(np.dot(a[max(0, -lag): n - max(0, lag)], b[max(0, lag): n - max(0, -lag)])) for lag in lags]
    return float(lags[int(np.argmax(scores))] * step_s)

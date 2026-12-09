"""Phoneme-level timing from Kokoro's predicted durations.

Kokoro predicts one duration per input symbol (plus a BOS and an EOS pad).
One duration frame is 600 samples at 24 kHz, i.e. 25 ms. This gives us an
alignment for free: no forced aligner is needed for synthetic speech.
Precision is about one frame (+/- 25 ms), which is enough for vowel-level
measurements but should be stated as a limitation.
"""
from __future__ import annotations

import numpy as np

from .phonemes import STRESS_MARKS

KOKORO_SR = 24_000
KOKORO_FRAME = 600  # samples per duration frame


def char_times(ps: str, pred_dur, sr: int = KOKORO_SR) -> np.ndarray:
    """(n_chars, 2) array of [start, end) times in seconds for every char of ``ps``.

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
    edges = np.concatenate([[0], np.cumsum(pred_dur)]) * KOKORO_FRAME / sr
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

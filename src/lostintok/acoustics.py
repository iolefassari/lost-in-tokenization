"""Acoustic correlates of lexical stress, measured on syllable nuclei.

For each nucleus we measure duration, mean and peak F0 (in semitones relative
to the token's median F0, which removes speaker register) and mean intensity.
Stress is relative, so the analysis always works on *differences* between the
two syllables that alternate in a minimal pair.
"""
from __future__ import annotations

import numpy as np
import parselmouth

CUES = ("dur_ms", "f0_mean_st", "f0_max_st", "int_db")


class Tracks:
    """F0 and intensity tracks of one waveform, computed once and queried per interval."""

    def __init__(self, wav: np.ndarray, sr: int, pitch_floor: float = 75.0, pitch_ceiling: float = 600.0):
        snd = parselmouth.Sound(np.asarray(wav, dtype=np.float64), sampling_frequency=sr)
        pitch = snd.to_pitch_ac(time_step=0.005, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
        f0 = pitch.selected_array["frequency"].astype(float)
        f0[f0 <= 0] = np.nan
        self.f0_t, self.f0 = pitch.xs(), f0
        voiced = f0[~np.isnan(f0)]
        self.f0_ref = float(np.median(voiced)) if len(voiced) else np.nan
        intensity = snd.to_intensity(minimum_pitch=100.0, time_step=0.005)
        self.int_t, self.int_db = intensity.xs(), intensity.values[0].astype(float)
        self.duration = snd.duration

    @staticmethod
    def _window(t: np.ndarray, v: np.ndarray, a: float, b: float) -> np.ndarray:
        sel = (t >= a) & (t < b)
        if not sel.any():  # interval shorter than a frame: take the nearest frame
            sel = np.zeros_like(t, dtype=bool)
            sel[np.argmin(np.abs(t - (a + b) / 2))] = True
        return v[sel]

    def nucleus(self, a: float, b: float) -> dict[str, float]:
        f = self._window(self.f0_t, self.f0, a, b)
        st = 12 * np.log2(f / self.f0_ref) if np.isfinite(self.f0_ref) else f * np.nan
        i = self._window(self.int_t, self.int_db, a, b)
        has_f0 = np.isfinite(st).any()
        return {
            "dur_ms": 1000.0 * (b - a),
            "f0_mean_st": float(np.nanmean(st)) if has_f0 else np.nan,
            "f0_max_st": float(np.nanmax(st)) if has_f0 else np.nan,
            "int_db": float(np.mean(i)),
        }

    def word(self, a: float, b: float) -> dict[str, float]:
        """Crude word-level features for the surface-cue baseline (no syllable information)."""
        f = self._window(self.f0_t, self.f0, a, b)
        i = self._window(self.int_t, self.int_db, a, b)
        return {
            "word_dur_ms": 1000.0 * (b - a),
            "utt_dur_ms": 1000.0 * self.duration,
            "word_f0_hz": float(np.nanmean(f)) if np.isfinite(f).any() else np.nan,
            "word_int_db": float(np.mean(i)),
        }


def spectral_centroid(wav: np.ndarray, sr: int, a: float, b: float) -> float:
    seg = np.asarray(wav[int(a * sr): int(b * sr)], dtype=np.float64)
    if len(seg) < 32:
        return np.nan
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1 / sr)
    return float((freqs * spec).sum() / (spec.sum() + 1e-12))

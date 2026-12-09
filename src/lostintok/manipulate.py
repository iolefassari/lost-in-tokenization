"""Cue transplant: a Fry-style experiment on synthetic minimal pairs.

Given two renditions of the same carrier sentence that differ only in the
stressed syllable of the target word (a *base* and a *donor*), we resynthesise
the base with one or more of the donor's prosodic cues:

* ``f0``  - the donor's pitch contour, time-warped segment by segment onto the base
* ``dur`` - the donor's segment durations
* ``int`` - the donor's segment-level intensity

Segmental content (and vowel quality) always comes from the base. Every
condition, including ``resynth`` (no cue changed), goes through the same PSOLA
resynthesis, so resynthesis artefacts are constant across conditions and
cannot act as a surface cue.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import parselmouth
from parselmouth.praat import call

CONDITIONS: dict[str, frozenset[str]] = {
    "resynth": frozenset(),
    "f0": frozenset({"f0"}),
    "dur": frozenset({"dur"}),
    "int": frozenset({"int"}),
    "all": frozenset({"f0", "dur", "int"}),
}


class SegmentMismatch(ValueError):
    """Base and donor do not have the same number of segments."""


@dataclass
class Transplant:
    wav: np.ndarray        # float32, same sample rate as the input
    base_edges: np.ndarray  # segment boundaries in the base, seconds
    out_edges: np.ndarray   # the same boundaries in the output timeline

    def to_output_time(self, t):
        """Map base-timeline times (e.g. nucleus intervals) into the output timeline."""
        return np.interp(t, self.base_edges, self.out_edges)


def _edges(segments: list[tuple[str, float, float]]) -> np.ndarray:
    e = np.array([segments[0][1]] + [s[2] for s in segments], dtype=float)
    return np.maximum.accumulate(e)  # guard against tiny negative steps from rounding


def _pitch_points(snd: parselmouth.Sound, floor: float, ceiling: float) -> tuple[np.ndarray, np.ndarray]:
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceiling)
    f = pitch.selected_array["frequency"]
    t = pitch.xs()
    voiced = f > 0
    return t[voiced], f[voiced]


def _segment_db(wav: np.ndarray, sr: int, edges: np.ndarray) -> np.ndarray:
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = wav[int(a * sr): max(int(b * sr), int(a * sr) + 1)]
        out.append(20 * np.log10(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-8))
    return np.array(out)


def transplant(
    base_wav: np.ndarray,
    base_segments: list[tuple[str, float, float]],
    donor_wav: np.ndarray,
    donor_segments: list[tuple[str, float, float]],
    cues: frozenset[str] | set[str],
    sr: int,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 600.0,
    max_gain_db: float = 12.0,
) -> Transplant:
    """Resynthesise ``base_wav`` with the donor's ``cues`` (any of f0, dur, int)."""
    unknown = set(cues) - {"f0", "dur", "int"}
    if unknown:
        raise ValueError(f"unknown cues {unknown}")
    if len(base_segments) != len(donor_segments):
        raise SegmentMismatch(f"{len(base_segments)} vs {len(donor_segments)} segments")

    base_edges = _edges(base_segments)
    donor_edges = _edges(donor_segments)
    base_d = np.diff(base_edges)
    donor_d = np.diff(donor_edges)
    speech = np.ones(len(base_d), dtype=bool)
    speech[[0, -1]] = False  # <lead> and <tail> are silence

    wav = base_wav.astype(np.float64).copy()

    # 1. intensity: smooth gain envelope through segment centres (base timeline)
    if "int" in cues:
        gains = _segment_db(donor_wav, sr, donor_edges) - _segment_db(wav, sr, base_edges)
        gains = np.where(speech, np.clip(gains, -max_gain_db, max_gain_db), 0.0)
        centres = (base_edges[:-1] + base_edges[1:]) / 2
        t = np.arange(len(wav)) / sr
        wav = wav * 10 ** (np.interp(t, centres, gains) / 20)

    snd = parselmouth.Sound(wav, sampling_frequency=sr)
    manip = call(snd, "To Manipulation", 0.01, pitch_floor, pitch_ceiling)

    # 2. F0: donor contour, warped piecewise-linearly from donor to base timeline
    if "f0" in cues:
        donor_snd = parselmouth.Sound(donor_wav.astype(np.float64), sampling_frequency=sr)
        t_d, f_d = _pitch_points(donor_snd, pitch_floor, pitch_ceiling)
        if len(t_d) == 0:
            raise ValueError("donor has no voiced frames")
        t_b = np.interp(t_d, donor_edges, base_edges)
        tier = call("Create PitchTier", "f0", 0.0, snd.duration)
        for tt, ff in zip(t_b, f_d):
            call(tier, "Add point", float(tt), float(ff))
        call([manip, tier], "Replace pitch tier")

    # 3. durations: piecewise-constant stretch factor per segment
    out_edges = base_edges.copy()
    if "dur" in cues:
        ratios = np.where(base_d > 1e-4, donor_d / np.maximum(base_d, 1e-4), 1.0)
        tier = call("Create DurationTier", "dur", 0.0, snd.duration)
        for (a, b), r in zip(zip(base_edges[:-1], base_edges[1:]), ratios):
            d = b - a
            if d <= 0:
                continue
            delta = min(0.001, d / 4)
            call(tier, "Add point", float(a + delta), float(r))
            call(tier, "Add point", float(b - delta), float(r))
        call([manip, tier], "Replace duration tier")
        out_edges = np.concatenate([[base_edges[0]], base_edges[0] + np.cumsum(base_d * ratios)])

    out = call(manip, "Get resynthesis (overlap-add)")
    y = out.values[0].astype(np.float32)
    peak = np.abs(y).max()
    if peak > 0.99:
        y = y * (0.99 / peak)
    return Transplant(wav=y, base_edges=base_edges, out_edges=out_edges)

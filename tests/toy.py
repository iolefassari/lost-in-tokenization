"""A toy 'synthesizer' with known stress cues, so the pipeline can be tested offline.

Stressed vowels are longer, higher and louder; everything else is constant.
It mimics Kokoro's interface: (waveform at 24 kHz, one duration per symbol + BOS/EOS),
and Kokoro's habit of sounding two frames earlier than its durations say.
"""
import numpy as np

from lostintok.alignment import KOKORO_FRAME, KOKORO_SR, LEAD_S
from lostintok.phonemes import STRESS_MARKS, VOWELS


def toy_synth(ps: str, voice: str = "toy", speed: float = 1.0, seed: int = 0):
    rng = np.random.default_rng(abs(hash((ps, voice, speed))) % 2**32 + seed)
    durs, chunks = [3], [np.zeros(3 * KOKORO_FRAME)]
    stressed_next = False
    base_f0 = 120 if voice.startswith("m") else 200
    for c in ps:
        if c in STRESS_MARKS:
            n, sig = 1, None
            stressed_next = True
        elif c in VOWELS:
            n = 5 if stressed_next else 3
            f0 = base_f0 * (1.25 if stressed_next else 1.0)
            amp = 0.5 if stressed_next else 0.25
            t = np.arange(n * KOKORO_FRAME) / KOKORO_SR
            sig = amp * sum(np.sin(2 * np.pi * h * f0 * t) / h for h in range(1, 8))
            stressed_next = False
        elif c in " .,":
            n, sig = 1, np.zeros(KOKORO_FRAME)
        else:
            n = 2
            sig = 0.03 * rng.standard_normal(n * KOKORO_FRAME)
        n = max(1, round(n / speed))
        durs.append(n)
        if sig is None:
            sig = chunks[-1][-KOKORO_FRAME:] if len(chunks[-1]) >= KOKORO_FRAME else np.zeros(KOKORO_FRAME)
        chunks.append(np.resize(sig, n * KOKORO_FRAME))
    durs.append(3)
    chunks.append(np.zeros(3 * KOKORO_FRAME))
    wav = np.concatenate(chunks).astype(np.float32)
    lead = int(round(LEAD_S * KOKORO_SR))  # the audio is early by this much; the length does not change
    return np.concatenate([wav[lead:], np.zeros(lead, dtype=np.float32)]), np.array(durs)

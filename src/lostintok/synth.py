"""Synthesis of controlled minimal pairs with Kokoro-82M, driven directly by IPA.

We bypass Kokoro's grapheme-to-phoneme step on purpose: the stress position is
exactly the one written in ``data/pairs_*.csv``, not whatever a G2P guesses for
an ambiguous spelling such as *ancora*.
"""
from __future__ import annotations

import numpy as np
import torch

from .phonemes import unknown_symbols


class KokoroSynth:
    def __init__(self, repo_id: str = "hexgrad/Kokoro-82M", device: str | None = None):
        from kokoro import KModel  # imported lazily: heavy, and only needed here

        self.repo_id = repo_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = KModel(repo_id=repo_id).to(self.device).eval()
        self.vocab = set(self.model.vocab)
        self._voices: dict[str, torch.Tensor] = {}

    def voice(self, name: str) -> torch.Tensor:
        if name not in self._voices:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo_id=self.repo_id, filename=f"voices/{name}.pt")
            self._voices[name] = torch.load(path, weights_only=True)
        return self._voices[name]

    def check(self, ps: str) -> None:
        bad = unknown_symbols(ps, self.vocab)
        if bad:
            raise ValueError(f"symbols not in Kokoro's vocabulary (would be silently dropped): {bad} in {ps!r}")
        if len(ps) > 510:
            raise ValueError(f"phoneme string too long ({len(ps)} > 510)")

    @torch.no_grad()
    def __call__(self, ps: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Return (waveform float32 at 24 kHz, predicted durations per input symbol)."""
        self.check(ps)
        pack = self.voice(voice).to(self.device)
        ref_s = pack[len(ps) - 1]  # same indexing as kokoro.KPipeline.infer
        out = self.model(ps, ref_s, speed, return_output=True)
        return out.audio.float().cpu().numpy(), out.pred_dur.cpu().numpy()

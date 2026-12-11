"""A uniform interface over three RVQ neural codecs from 🤗 transformers.

All three run at 24 kHz, so the same waveform goes into each without resampling:

* EnCodec  (facebook/encodec_24khz) - 75 Hz frames, up to 32 codebooks of 1024
* DAC      (descript/dac_24khz)     - 75 Hz frames, 32 codebooks of 1024 (1.5 to 24 kbps)
* Mimi     (kyutai/mimi)            - 12.5 Hz frames, up to 32 codebooks of 2048;
                                      codebook 0 is distilled from WavLM ("semantic")

Residual VQ is greedy, so the first k codes obtained at full depth are exactly
the codes obtained when encoding with k codebooks: we encode once and decode
every prefix ``codes[:k]``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

DEFAULT_REPOS = {
    "encodec": "facebook/encodec_24khz",
    "dac": "descript/dac_24khz",
    "mimi": "kyutai/mimi",
}

# Frame rate (Hz) and codebook size of the three codecs. These are facts about the models, written here
# once. They are checked against the loaded checkpoint (``load_codec``) and against the number of code
# frames each time a waveform is encoded (``Codec.encode``), because a wrong frame rate is silent: every
# analysis that maps a time interval to code frames reads the wrong frames and still returns numbers.
# This happened with DAC up to 11 December 2026: the configuration file of ``descript/dac_24khz`` carries
# a stale ``hop_length`` of 512, while the model's strides (2, 4, 5, 8) give 320 samples per frame.
NOMINAL = {"encodec": (75.0, 1024), "dac": (75.0, 1024), "mimi": (12.5, 2048)}
FRAME_TOLERANCE = 2  # code frames
ONSET_TOLERANCE_S = 0.06  # reach of the encoders around a sound: well below the length of a vowel
ONSET_ERROR_S = 0.25      # beyond this the time axis is wrong, not blurred


def nominal_kbps(name: str, k: int) -> float:
    """Bitrate of the first ``k`` codebooks of a codec, from its nominal frame rate and codebook size."""
    rate, size = NOMINAL[name]
    return float(k * np.log2(size) * rate / 1000)


@dataclass
class Encoded:
    codes: torch.Tensor   # (n_q, T) long, on the codec's device
    n_samples: int        # length of the input waveform
    extra: dict           # codec-specific state needed to decode (e.g. EnCodec scales)


class Codec:
    name: str
    sampling_rate: int
    frame_rate: float
    max_levels: int

    def __init__(self, model, device):
        self.model = model.to(device).eval()
        self.device = device

    # --- API --------------------------------------------------------------
    @torch.no_grad()
    def encode(self, wav: np.ndarray) -> Encoded:
        x = torch.as_tensor(np.asarray(wav, dtype=np.float32), device=self.device)[None, None, :]
        codes, extra = self._encode(x)
        expected = x.shape[-1] * self.frame_rate / self.sampling_rate
        if abs(codes.shape[-1] - expected) > FRAME_TOLERANCE:
            raise RuntimeError(
                f"{self.name}: {codes.shape[-1]} code frames for {x.shape[-1] / self.sampling_rate:.2f} s of audio, "
                f"but a frame rate of {self.frame_rate:g} Hz predicts {expected:.1f}. The frame rate is wrong, "
                "so time intervals would be mapped to the wrong code frames."
            )
        return Encoded(codes=codes, n_samples=x.shape[-1], extra=extra)

    @torch.no_grad()
    def decode(self, enc: Encoded, k: int) -> np.ndarray:
        """Waveform reconstructed from the first ``k`` codebooks, trimmed/padded to the input length."""
        if not 1 <= k <= enc.codes.shape[0]:
            raise ValueError(f"k={k} outside [1, {enc.codes.shape[0]}]")
        y = self._decode(enc.codes[:k], enc.extra).float().flatten().cpu().numpy()
        if len(y) >= enc.n_samples:
            return y[: enc.n_samples]
        return np.pad(y, (0, enc.n_samples - len(y)))

    @torch.no_grad()
    def level_embeddings(self, enc: Encoded, k: int) -> np.ndarray:
        """(D, T) continuous vectors of codebook ``k`` alone (0-based): what this level adds."""
        return self._level(enc.codes, k).float().squeeze(0).cpu().numpy()

    @torch.no_grad()
    def prefix_embeddings(self, enc: Encoded, k: int) -> np.ndarray:
        """(D, T) quantized latent reconstructed from the first ``k`` codebooks."""
        return self._prefix(enc.codes[:k]).float().squeeze(0).cpu().numpy()

    def kbps(self, k: int) -> float:
        bits = np.log2(self.codebook_size)
        return k * bits * self.frame_rate / 1000

    # --- per-codec implementations ----------------------------------------
    def _encode(self, x):
        raise NotImplementedError

    def _decode(self, codes, extra):
        raise NotImplementedError

    def _level(self, codes, k):
        raise NotImplementedError

    def _prefix(self, codes):
        raise NotImplementedError


class EncodecCodec(Codec):
    name = "encodec"

    def __init__(self, model, device):
        super().__init__(model, device)
        cfg = model.config
        self.sampling_rate = cfg.sampling_rate
        self.frame_rate = cfg.frame_rate
        self.codebook_size = cfg.codebook_size
        self.max_bandwidth = max(cfg.target_bandwidths)
        self.max_levels = len(model.quantizer.layers)

    def _encode(self, x):
        out = self.model.encode(x, bandwidth=self.max_bandwidth, return_dict=True)
        codes = out.audio_codes  # (n_chunks, B, n_q, T)
        if codes.shape[0] != 1:
            raise RuntimeError("chunked EnCodec models are not supported")
        return codes[0, 0], {"scales": out.audio_scales}

    def _decode(self, codes, extra):
        return self.model.decode(codes[None, None], extra["scales"], return_dict=True).audio_values

    def _level(self, codes, k):
        return self.model.quantizer.layers[k].decode(codes[k][None])  # (1, D, T)

    def _prefix(self, codes):
        return self.model.quantizer.decode(codes[:, None])  # expects (n_q, B, T)


class DacCodec(Codec):
    name = "dac"

    def __init__(self, model, device):
        super().__init__(model, device)
        cfg = model.config
        self.sampling_rate = cfg.sampling_rate
        # samples per frame = product of the encoder strides. ``cfg.hop_length`` is not used: in the
        # configuration file of descript/dac_24khz it is 512, a leftover of the 44.1 kHz model
        self.frame_rate = cfg.sampling_rate / int(np.prod(cfg.downsampling_ratios))
        self.codebook_size = cfg.codebook_size
        self.max_levels = cfg.n_codebooks

    def _encode(self, x):
        out = self.model.encode(x, return_dict=True)
        return out.audio_codes[0], {}

    def _decode(self, codes, extra):
        return self.model.decode(audio_codes=codes[None], return_dict=True).audio_values

    def _level(self, codes, k):
        # low-dimensional code vector of level k (DAC uses factorised codes; out_proj is linear)
        q = self.model.quantizer.quantizers[k]
        return q.codebook.weight[codes[k][None]].transpose(1, 2)

    def _prefix(self, codes):
        return self.model.quantizer.from_codes(codes[None])[0]


class MimiCodec(Codec):
    name = "mimi"

    def __init__(self, model, device):
        super().__init__(model, device)
        cfg = model.config
        self.sampling_rate = cfg.sampling_rate
        self.frame_rate = cfg.frame_rate
        self.codebook_size = cfg.codebook_size
        self.max_levels = cfg.num_quantizers
        self.n_semantic = cfg.num_semantic_quantizers

    def _encode(self, x):
        out = self.model.encode(x, num_quantizers=self.max_levels, return_dict=True)
        return out.audio_codes[0], {}

    def _decode(self, codes, extra):
        return self.model.decode(codes[None], return_dict=True).audio_values

    def _level(self, codes, k):
        q = self.model.quantizer
        if k < self.n_semantic:
            layer = q.semantic_residual_vector_quantizer.layers[k]
        else:
            layer = q.acoustic_residual_vector_quantizer.layers[k - self.n_semantic]
        return layer.decode(codes[k][None])

    def _prefix(self, codes):
        return self.model.quantizer.decode(codes[None])


def load_codec(name: str, repo_id: str | None = None, device: str | None = None) -> Codec:
    import transformers as T

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    repo_id = repo_id or DEFAULT_REPOS[name]
    if name == "encodec":
        codec = EncodecCodec(T.EncodecModel.from_pretrained(repo_id), device)
    elif name == "dac":
        codec = DacCodec(T.DacModel.from_pretrained(repo_id), device)
    elif name == "mimi":
        codec = MimiCodec(T.MimiModel.from_pretrained(repo_id), device)
    else:
        raise ValueError(f"unknown codec {name!r}")
    check_nominal(codec)
    return codec


def check_nominal(codec: Codec) -> None:
    """Stop if the loaded model does not have the frame rate and codebook size written in ``NOMINAL``."""
    found = (float(codec.frame_rate), int(codec.codebook_size))
    if found != NOMINAL[codec.name]:
        raise ValueError(f"{codec.name}: the loaded model has (frame rate, codebook size) = {found}, "
                         f"expected {NOMINAL[codec.name]}. Bitrates and probe windows would be wrong.")


def burst_onset_offset(codec: Codec, seconds: float = 3.0, burst: tuple[float, float] = (1.6, 2.0),
                       seed: int = 0) -> float:
    """Where on the time axis do the codes react to a sound? A self-test of the mapping from time to frames.

    A loud tone is added to quiet noise between ``burst[0]`` and ``burst[1]`` seconds. The first code frame
    that changes should be the one that contains the start of the tone, give or take the reach of the
    encoder. Returns the start time of that frame, computed with ``codec.frame_rate``, minus the start of
    the tone, in seconds: within ``ONSET_TOLERANCE_S`` or one frame when the mapping is right. With the
    frame rate that the stale DAC configuration gave, it is about one second.
    """
    sr = codec.sampling_rate
    quiet = (0.01 * np.random.default_rng(seed).standard_normal(int(seconds * sr))).astype(np.float32)
    loud = quiet.copy()
    a, b = int(burst[0] * sr), int(burst[1] * sr)
    loud[a:b] += (0.5 * np.sin(2 * np.pi * 220 * np.arange(a, b) / sr)).astype(np.float32)
    k = min(8, codec.max_levels)
    change = np.linalg.norm(codec.prefix_embeddings(codec.encode(loud), k)
                            - codec.prefix_embeddings(codec.encode(quiet), k), axis=0)
    if change.max() == 0:
        return float("nan")
    first = int(np.argmax(change > 0.5 * change.max()))
    return first / codec.frame_rate - burst[0]


def frames_in(t0: float, t1: float, frame_rate: float, n_frames: int) -> np.ndarray:
    """Indices of codec frames whose centre falls in [t0, t1); nearest frame if none."""
    centres = (np.arange(n_frames) + 0.5) / frame_rate
    idx = np.where((centres >= t0) & (centres < t1))[0]
    if len(idx) == 0:
        idx = np.array([int(np.argmin(np.abs(centres - (t0 + t1) / 2)))])
    return idx

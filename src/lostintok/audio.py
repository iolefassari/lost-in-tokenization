from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import yaml


def save_wav(path: str | Path, wav: np.ndarray, sr: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(wav, dtype=np.float32), sr, subtype="PCM_16")


def load_wav(path: str | Path, sr: int) -> np.ndarray:
    wav, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if file_sr != sr:
        raise ValueError(f"{path}: {file_sr} Hz, expected {sr} Hz")
    return wav


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

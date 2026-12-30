"""ACE-Step reference preprocessing, VAE sampling and tiled waveform decoding."""

import math
import os
import random
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from torch import Tensor

from .backbone import Models

RATE = 48_000
HOP = 1_920


def seed_inference(seed: int) -> None:
    """Fix reference crop, latent sampling and PyTorch execution for one run."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def read_reference(path: Path) -> Tensor:
    """Read a non-silent clip and sample ten seconds from each third after repetition."""
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(samples.T)[:2]
    if audio.numel() == 0 or not torch.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite recording: {path.name}")
    if audio.shape[0] == 1:
        audio = torch.cat([audio, audio])
    if sr != RATE:
        audio = torchaudio.transforms.Resample(sr, RATE)(audio)
    audio = audio.clamp(-1.0, 1.0)
    if torch.all(audio.abs() < 1e-6):
        raise ValueError(f"Silent recording: {path.name}")
    size = 10 * RATE
    if audio.shape[-1] < 3 * size:
        audio = audio.repeat(1, math.ceil(3 * size / audio.shape[-1]))
    third = audio.shape[-1] // 3
    windows = []
    for i, end in enumerate((third, 2 * third, audio.shape[-1])):
        start = i * third + random.randint(0, end - i * third - size)
        windows.append(audio[:, start:start + size])
    return torch.cat(windows, dim=-1)


@torch.no_grad()
def encode_reference(models: Models, path: Path) -> Tensor:
    """Extract the unmodified [1, 1, 2048] timbre token from a reference recording."""
    audio = read_reference(path)[None].to("cuda", torch.bfloat16)
    latent = models.vae.encode(audio).latent_dist.sample()
    order = torch.zeros(1, device=latent.device, dtype=torch.long)
    token, _ = models.model.encoder.timbre_encoder(latent.transpose(1, 2).contiguous(), order)
    return token


@torch.no_grad()
def decode(models: Models, latent: Tensor, chunk_size: int) -> Tensor:
    """Decode overlapping windows, keep their central halves and normalize to −1 dBFS."""
    if chunk_size not in (128, 256):
        raise ValueError("Expected a 128- or 256-frame VAE chunk")
    overlap, stride = chunk_size // 4, chunk_size // 2
    frames = latent.transpose(1, 2).contiguous()
    pieces = []
    for start in range(0, frames.shape[-1], stride):
        left = max(0, start - overlap)
        chunk = frames[:, :, left:start + stride + overlap]
        wave = models.vae.decode(chunk).sample[0]
        trim = (start - left) * HOP
        pieces.append(wave[:, trim:trim + stride * HOP].cpu())
    audio = torch.cat(pieces, dim=-1).float()
    if not torch.isfinite(audio).all() or audio.abs().max() < 1e-6:
        raise ValueError("Generated invalid or silent audio")
    audio = audio / audio.abs().max().clamp_min(1.0)
    return audio * (10 ** (-1 / 20) / audio.abs().max())

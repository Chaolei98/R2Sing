"""Condition-space reward ascent and the ACE-Step dual-branch Euler sampler."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from tqdm import trange
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

GUIDANCE = 7.0
STEPS = 50


def reward(clean: Tensor, current: Tensor, raw: Tensor, mask: Tensor) -> Tensor:
    """Combine latent temporal variation with a penalty on valid timbre positions."""
    valid = mask.unsqueeze(-1).to(current.dtype)
    delta = current - raw
    temporal = (clean[:, 1:] - clean[:, :-1]).pow(2).mean()
    penalty = (delta.pow(2) * valid).sum() / valid.sum().clamp_min(1.0)
    return temporal - 0.05 * penalty


def project(gradient: Tensor, direction: Tensor, mask: Tensor) -> Tensor:
    """Project onto the fixed initial displacement, then normalize over valid tokens."""
    valid = mask.unsqueeze(-1).to(gradient.dtype)
    q = direction * valid
    denom = q.pow(2).sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    coefficient = (gradient * valid * q).sum(dim=(1, 2), keepdim=True) / denom
    projected = coefficient * q * valid
    count = valid.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    rms = (projected.pow(2).sum(dim=(1, 2), keepdim=True) / count).sqrt().clamp_min(1e-6)
    return projected / rms


@dataclass
class Conditioning:
    """Static inputs for a single recording and a single lyric–caption pair."""

    decoder: nn.Module
    lyrics: Tensor
    caption: Tensor
    null: Tensor
    source: Tensor
    raw: Tensor
    mask: Tensor
    direction: Tensor

    def predict(
        self, z: Tensor, time: Tensor, timbre: Tensor, cache: EncoderDecoderCache | None,
    ) -> tuple[Tensor, Tensor]:
        """Pack valid tokens in ACE-Step order and obtain both velocity predictions."""
        condition = torch.cat([self.lyrics, timbre, self.caption], dim=1)
        pair = torch.cat([condition, self.null.expand_as(condition)])
        times = time * z.new_ones(2)
        output = self.decoder(
            hidden_states=torch.cat([z, z]), timestep=times, timestep_r=times,
            attention_mask=None, encoder_hidden_states=pair, encoder_attention_mask=None,
            context_latents=self.source, use_cache=cache is not None, past_key_values=cache,
        )[0]
        return output.chunk(2)

    @torch.enable_grad()
    def refine(self, z: Tensor, time: Tensor, current: Tensor, step_size: float) -> Tensor:
        """Probe the current clean latent and update only the detached timbre condition."""
        h = current.detach().clone().requires_grad_(True)
        positive, negative = self.predict(z, time, h, None)
        clean = z - (negative + GUIDANCE * (positive - negative)) * time
        value = reward(clean, h, self.raw, self.mask)
        gradient, = torch.autograd.grad(value, h)
        return (h + step_size * project(gradient, self.direction, self.mask)).detach()


@torch.no_grad()
def sample(
    inputs: Conditioning, initial: Tensor, strength: float, seed: int, *, refresh_kv: bool,
) -> Tensor:
    """Refine before the Euler step, optionally refreshing the solver's cross-attention."""
    from ace_xl.apg_guidance import MomentumBuffer, apg_forward

    source = inputs.source
    generator = torch.Generator(device=source.device).manual_seed(seed)
    z = torch.randn(
        (1, source.shape[1], source.shape[2] // 2),
        device=source.device, dtype=source.dtype, generator=generator,
    )
    times = torch.linspace(1, 0, STEPS + 1, device=z.device, dtype=z.dtype)
    # In the original XL-SFT run only the solver carried K/V across timesteps.
    cache = None if refresh_kv else EncoderDecoderCache(DynamicCache(), DynamicCache())
    h = initial
    momentum = MomentumBuffer()
    for i in trange(STEPS, desc="R2Sing"):
        time = times[i]
        size = strength * 0.03 * math.sin(math.pi * ((i + 1) / STEPS)) ** 2
        h = inputs.refine(z, time, h, size)
        positive, negative = inputs.predict(z, time, h, cache)
        velocity = apg_forward(
            positive, negative, guidance_scale=GUIDANCE, momentum_buffer=momentum, dims=[1],
        )
        z = z - velocity * (time - times[i + 1])
    if not torch.isfinite(h).all() or not torch.isfinite(z).all():
        raise ValueError("Non-finite latent or timbre condition")
    return z

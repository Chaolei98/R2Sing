"""Estimate the R2Sing rank-one transfer direction and its adaptive scales."""

from collections import defaultdict
from collections.abc import Iterable

import torch
from torch.nn.functional import cosine_similarity

Payload = dict[str, torch.Tensor]
Pair = tuple[str, Payload, Payload]


def _unpack(payload: Payload) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one CPU condition [L, D] and its validity mask [L]."""
    condition = payload["condition"].detach().to(device="cpu", dtype=torch.float32)
    mask = payload["mask"].detach().to(device="cpu", dtype=torch.bool)
    if condition.ndim == 3:
        condition = condition.squeeze(0)
    if mask.ndim == 2:
        mask = mask.squeeze(0)
    if condition.ndim != 2 or mask.shape != condition.shape[:1] or not condition.numel():
        raise ValueError("Expected one nonempty [L, D] condition and an [L] mask.")
    return condition, mask


def _average(directions: list[Payload]) -> Payload:
    """Compute each position's mean over pairs valid at that position."""
    values = torch.stack([direction["condition"] for direction in directions])
    masks = torch.stack([direction["mask"] for direction in directions])
    counts = masks.unsqueeze(-1).float().sum(dim=0).clamp_min(1.0)
    return {"condition": values.sum(dim=0) / counts, "mask": masks.any(dim=0)}


def _rank_one(target: torch.Tensor, speakers: list[torch.Tensor]) -> torch.Tensor:
    """Project the global direction onto the leading centered component."""
    # The experiment included the global file alongside the per-singer files.
    rows = torch.stack([direction.flatten() for direction in [*speakers, target]])
    mean = rows.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(rows - mean, full_matrices=False)
    basis = vh[:1].T
    projection = basis @ (basis.T @ (target.flatten() - mean[0]))
    return (projection + mean[0]).reshape_as(target)


def build_prior(pairs: Iterable[Pair]) -> Payload:
    """Return the projected prior from (singer ID, speech, singing) condition triples.

    Conditions use the keys ``condition`` and ``mask``. The global mean weights
    each valid pair equally, regardless of how many pairs its singer contributed.
    """
    directions: list[Payload] = []
    groups: dict[str, list[Payload]] = defaultdict(list)
    for singer, speech, singing in pairs:
        spoken, speech_mask = _unpack(speech)
        sung, singing_mask = _unpack(singing)
        if spoken.shape != sung.shape or (
            directions and spoken.shape != directions[0]["condition"].shape
        ):
            raise ValueError("All speech and singing conditions must have the same shape.")
        mask = speech_mask & singing_mask
        delta = (sung - spoken).masked_fill(~mask.unsqueeze(-1), 0.0)
        direction = {"condition": delta, "mask": mask}
        directions.append(direction)
        groups[singer].append(direction)

    if not directions:
        raise ValueError("At least one speech–singing pair is required.")
    prior = _average(directions)
    if not prior["mask"].any():
        raise ValueError("No speech–singing pair has a shared valid position.")
    speakers = [_average(groups[name])["condition"] for name in sorted(groups)]
    prior["condition"] = _rank_one(prior["condition"], speakers)
    return prior


def adaptive_scales(reference: Payload, prior: Payload) -> tuple[float, float]:
    """Return injection and reward scales from cosine over shared valid positions."""
    speech, speech_mask = _unpack(reference)
    direction, prior_mask = _unpack(prior)
    if speech.shape != direction.shape:
        return 0.35, 0.15
    mask = speech_mask & prior_mask
    if not mask.any():
        return 0.35, 0.15
    score = cosine_similarity(speech[mask].reshape(1, -1), direction[mask].reshape(1, -1))
    distance = 1.0 - max(0.0, min(1.0, (score.item() + 1.0) * 0.5))
    return 0.15 + distance * (0.60 - 0.15), 0.05 + distance * (0.30 - 0.05)

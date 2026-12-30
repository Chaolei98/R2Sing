"""Estimate a local rank-one prior from paired GTSinger recordings."""

import argparse
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors.torch import save_file
from tqdm import tqdm

from .audio import encode_reference, seed_inference
from .backbone import Models
from .pairs import iter_pairs
from .prior import Pair, Payload, build_prior


def _feature(models: Models, path: Path) -> Payload:
    """Return a single unpadded timbre condition and its valid-position mask."""
    condition = encode_reference(models, path).squeeze(0).cpu().float()
    return {"condition": condition, "mask": torch.ones(condition.shape[0], dtype=torch.bool)}


def _features(models: Models, pairs: list[tuple[str, Path, Path]]) -> Iterator[Pair]:
    """Encode speech and singing separately per take, including repeated speech files."""
    for speaker, speech, singing in tqdm(pairs, desc="GTSinger pairs"):
        yield speaker, _feature(models, speech), _feature(models, singing)


def main() -> None:
    """Count or encode the paired takes, then save only the aggregate direction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local GTSinger directory")
    parser.add_argument("--checkpoints", type=Path, help="External model directory")
    parser.add_argument("--output", type=Path, help="New local .safetensors file")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--count-only", action="store_true")
    args = parser.parse_args()
    if not args.count_only:
        if not args.checkpoints or not args.output:
            parser.error("Extraction requires --checkpoints and --output (README section 4).")
        if args.output.suffix != ".safetensors" or args.output.exists() or args.output.is_symlink():
            parser.error("Choose a new .safetensors output file")
    pairs = list(iter_pairs(args.data))
    counts = Counter(speaker for speaker, _, _ in pairs)
    print(f"{len(pairs)} pairs from {len(counts)} singers", dict(sorted(counts.items())))
    if args.count_only:
        return
    seed_inference(args.seed)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Extracting XL features requires CUDA with BF16 support.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    models = Models(args.checkpoints, extract_only=True)
    seed_inference(args.seed)
    prior = build_prior(_features(models, pairs))
    save_file(prior, args.output)
    print(f"Saved {args.output.name}")


if __name__ == "__main__":
    main()

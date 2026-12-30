"""Run R2Sing on one speech recording or a JSON list of requests."""

import argparse
import json
import re
from pathlib import Path

import soundfile as sf
import torch

from .audio import RATE, seed_inference
from .backbone import Models
from .pipeline import load_prior, reference_scales, render
from .prior import Payload
from .sampling import GUIDANCE, STEPS


def arguments() -> argparse.Namespace:
    """Accept a prompt list or one speech, lyrics and caption triplet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True, help="External model directory")
    parser.add_argument("--prior", type=Path, required=True,
                        help="Local .safetensors file produced by python -m r2sing.extract")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", type=Path)
    source.add_argument("--input-json", type=Path)
    parser.add_argument("--lyrics", type=Path, help="UTF-8 text file with section tags")
    parser.add_argument("--caption")
    parser.add_argument("--language", choices=["zh", "en"], help="Lyric language (default en)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--limit", type=int, help="Process only the first N records")
    parser.add_argument("--decode-chunk", type=int, choices=(128, 256), default=128,
                        help="VAE window size in latent frames (default 128)")
    parser.add_argument("--refresh-kv", action="store_true",
                        help="Recompute solver keys and values after every reward update")
    args = parser.parse_args()
    if not args.prior.is_file():
        parser.error("Missing --prior file. Run python -m r2sing.extract first (README section 4).")
    if args.reference and (not args.lyrics or not args.caption):
        parser.error("--reference requires --lyrics and --caption")
    if args.input_json and (args.lyrics or args.caption or args.language):
        parser.error("Supply lyrics, caption and language in each JSON record")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def records(args: argparse.Namespace) -> list[dict]:
    """Resolve paths relative to the manifest and validate unique output names."""
    if args.input_json:
        entries = json.loads(args.input_json.read_text(encoding="utf-8"))
        root = args.input_json.parent
    else:
        entries = [dict(prompt_id="sample", reference_audio=str(args.reference),
                        lyrics=args.lyrics.read_text(encoding="utf-8").strip(),
                        caption=args.caption, vocal_language=args.language or "en")]
        root = Path.cwd()
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty JSON array")
    selected = entries[:args.limit]
    seen = set()
    for item in selected:
        name = item["prompt_id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in seen:
            raise ValueError(f"Unsafe or duplicate prompt_id: {name}")
        seen.add(name)
        if not item["lyrics"].strip() or not item["caption"].strip():
            raise ValueError(f"Missing caption or lyrics for {name}")
        language = item.get("vocal_language") or item.get("language") or "en"
        if language not in ("en", "zh"):
            raise ValueError(f"Expected en or zh for {name}")
        reference = root / item["reference_audio"]
        if not reference.is_file():
            raise FileNotFoundError(reference)
        item["reference_audio"] = str(reference)
    return selected


def generate_batch(
    models: Models, prior: Payload, items: list[dict], args: argparse.Namespace,
) -> None:
    """Cache adaptive scales before each per-song reseed, as in the original batch run."""
    seed_inference(args.seed)
    scales = {}
    for item in items:
        reference = Path(item["reference_audio"])
        if reference not in scales:
            scales[reference] = reference_scales(models, prior, reference)
        alpha, strength = scales[reference]
        audio = render(
            models, prior, item, args.seed, alpha, strength,
            refresh_kv=args.refresh_kv, decode_chunk=args.decode_chunk,
        )
        output = args.output_dir / (item["prompt_id"] + ".wav")
        with output.open("xb") as stream:
            sf.write(stream, audio.T.numpy(), RATE, format="WAV", subtype="FLOAT")
        print(f"{output.name}  seed={args.seed} steps={STEPS} guidance={GUIDANCE} "
              f"alpha={alpha:.9f} reward={strength:.9f} chunk={args.decode_chunk} "
              f"refresh_kv={args.refresh_kv}")


def main() -> None:
    """Render one WAV per request and log only non-identifying generation settings."""
    args = arguments()
    items = records(args)
    for item in items:
        output = args.output_dir / (item["prompt_id"] + ".wav")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Choose a new --output-dir. File exists: {output}")
    prior = load_prior(args.prior)
    seed_inference(args.seed)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("R2Sing needs a CUDA GPU with BF16 support.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    generate_batch(Models(args.checkpoints), prior, items, args)


if __name__ == "__main__":
    main()

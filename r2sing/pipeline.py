"""Build one unpadded R2Sing condition and render a 30-second waveform."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor

from .audio import decode, encode_reference, seed_inference
from .backbone import Models
from .prior import Payload, adaptive_scales
from .sampling import Conditioning, sample


def load_prior(path: Path) -> Payload:
    """Load a user-computed XL-SFT direction and reject invalid or empty tokens."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing --prior {path}. Run python -m r2sing.extract first.")
    prior = load_file(path, device="cpu")
    if "condition" not in prior or "mask" not in prior:
        raise ValueError("Expected a local prior produced by python -m r2sing.extract")
    token, mask = prior["condition"], prior["mask"]
    if token.shape != (1, 2048) or mask.shape != (1,) or not mask.bool().all():
        raise ValueError("Expected one valid rank-1 XL-SFT direction with shape [1, 2048]")
    if not torch.isfinite(token).all() or not token.any():
        raise ValueError("Prior must be finite and nonzero")
    return prior


def reference_scales(models: Models, prior: Payload, reference: Path) -> tuple[float, float]:
    """Measure the two strengths on the first encounter of each reference."""
    raw = encode_reference(models, reference)
    reference_token = {"condition": raw, "mask": torch.ones_like(prior["mask"])}
    return adaptive_scales(reference_token, prior)


def prompts(record: dict) -> tuple[str, str]:
    """Build the exact textual conditioning templates, including final newlines."""
    language = record.get("vocal_language") or record.get("language") or "en"
    caption = (
        "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n"
        f"# Caption\n{record['caption']}\n\n# Metas\n"
        f"- bpm: {record.get('bpm') or 'N/A'}\n"
        f"- timesignature: {record.get('timesignature') or '4'}\n"
        f"- keyscale: {record.get('keyscale') or 'N/A'}\n"
        "- duration: 30 seconds\n<|endoftext|>\n"
    )
    lyrics = f"# Languages\n{language}\n\n# Lyric\n{record['lyrics']}<|endoftext|>"
    return caption, lyrics


def _encode_text(models: Models, record: dict) -> tuple[Tensor, Tensor]:
    """Use contextual caption representations and the input embedding table for lyrics."""
    caption, lyrics = prompts(record)
    kwargs = dict(padding="longest", truncation=True, return_tensors="pt")
    text_ids = models.tokenizer(caption, max_length=256, **kwargs).input_ids.to("cuda")
    lyric_ids = models.tokenizer(lyrics, max_length=2048, **kwargs).input_ids.to("cuda")
    tokens = models.text(input_ids=text_ids).last_hidden_state
    text = models.model.encoder.text_projector(tokens)
    lyric = models.model.encoder.lyric_encoder(
        inputs_embeds=models.text.embed_tokens(lyric_ids),
        attention_mask=torch.ones_like(lyric_ids),
    ).last_hidden_state
    return text, lyric


@torch.no_grad()
def render(
    models: Models, prior: Payload, record: dict, seed: int, alpha: float, strength: float,
    *, refresh_kv: bool = False, decode_chunk: int = 128,
) -> Tensor:
    """Reseed for generation after the separate reference pass and return a stereo waveform."""
    seed_inference(seed)
    raw = encode_reference(models, Path(record["reference_audio"]))
    mask = prior["mask"].bool().unsqueeze(0).to(raw.device)
    initial = (raw + alpha * prior["condition"].to(raw)[None]) * mask.unsqueeze(-1)
    text, lyric = _encode_text(models, record)
    inputs = Conditioning(
        models.model.decoder, lyric, text, models.model.null_condition_emb,
        models.source, raw, mask, initial - raw,
    )
    latent = sample(inputs, initial, strength, seed, refresh_kv=refresh_kv)
    return decode(models, latent, decode_chunk)

"""Connect R2Sing to externally installed ACE-Step modules and local checkpoints."""

import copy
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderOobleck
from safetensors import safe_open
from torch import nn
from transformers import AutoModel, AutoTokenizer

XL = "acestep-v15-xl-sft"


def _components(folder: Path, extract_only: bool) -> nn.Module:
    """Select the required upstream modules without allocating unused model weights."""
    try:
        from ace_xl import modeling_acestep_v15_xl_base as xl
    except ImportError as exc:
        raise ImportError(
            "Cannot import the external ACE-Step XL-SFT package. See README section 3 "
            "and check PYTHONPATH and requirements.txt."
        ) from exc
    config = xl.AceStepConfig.from_pretrained(folder, local_files_only=True)
    config._attn_implementation = "sdpa"
    enc = copy.deepcopy(config)
    for key in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads"):
        setattr(enc, key, getattr(config, "encoder_" + key))
    with init_empty_weights(include_buffers=False):
        model = nn.Module()
        if extract_only:
            model.encoder = nn.Module()
            model.encoder.timbre_encoder = xl.AceStepTimbreEncoder(enc)
        else:
            model.encoder = xl.AceStepConditionEncoder(enc)
            model.decoder = xl.AceStepDiTModel(config)
            model.null_condition_emb = nn.Parameter(torch.empty(1, 1, enc.hidden_size))
    return model


def _load_shards(model: nn.Module, folder: Path) -> None:
    """Load the selected parameters only. A missing or malformed tensor fails strict loading."""
    index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))
    files = index["weight_map"]
    state = {}
    needed = model.state_dict().keys()
    for shard in sorted({files[name] for name in needed}):
        with safe_open(folder / shard, framework="pt", device="cpu") as handle:
            for name in needed:
                if files[name] == shard:
                    state[name] = handle.get_tensor(name).to(dtype=torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)


class Models:
    """Load the local VAE, timbre encoder and optional synthesis components."""

    def __init__(self, root: Path, *, extract_only: bool = False) -> None:
        """Read checkpoint data without importing or modifying checkpoint Python files."""
        folder = root / XL
        if not (folder / "config.json").is_file():
            raise FileNotFoundError(f"Missing {folder / 'config.json'}. See README section 3.")
        self.model = _components(folder, extract_only)
        _load_shards(self.model, folder)
        self.model.eval().requires_grad_(False).to("cuda", torch.bfloat16)
        # Match XL-SFT's BF16 matmul dispatch on transposed patch features.
        # autograd.grad requests only the timbre gradient and never updates weights.
        if not extract_only:
            self.model.decoder.requires_grad_(True)
        self.vae = AutoencoderOobleck.from_pretrained(root / "vae", local_files_only=True)
        self.vae.eval().requires_grad_(False).to("cuda", torch.bfloat16)
        if extract_only:
            return
        qwen = root / "Qwen3-Embedding-0.6B"
        self.tokenizer = AutoTokenizer.from_pretrained(qwen, local_files_only=True)
        self.text = AutoModel.from_pretrained(qwen, local_files_only=True)
        self.text.eval().requires_grad_(False).to("cuda", torch.bfloat16)
        silence = torch.load(folder / "silence_latent.pt", map_location="cpu", weights_only=True)
        silence = silence.transpose(1, 2)[:, :750].to("cuda", torch.bfloat16)
        if silence.shape != (1, 750, 64):
            raise ValueError("Unexpected XL-SFT silence_latent.pt layout")
        self.source = torch.cat([silence, torch.ones_like(silence)], dim=-1).repeat(2, 1, 1)

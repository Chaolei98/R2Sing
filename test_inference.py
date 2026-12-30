"""Check the public inference contract on CPU without a model download."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import soundfile as sf
import torch
from safetensors.torch import save_file
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from r2sing.audio import RATE, read_reference, seed_inference
from r2sing.generate import arguments, records
from r2sing.pipeline import load_prior, prompts
from r2sing.sampling import Conditioning, project, reward, sample


def tiny_decoder() -> torch.nn.Module:
    """Create a two-layer XL-style decoder for checking cache and gradient paths."""
    from ace_xl.modeling_acestep_v15_xl_base import AceStepConfig, AceStepDiTModel

    config = AceStepConfig(
        hidden_size=16, intermediate_size=32, patch_size=2, encoder_hidden_size=16,
        num_hidden_layers=2, in_channels=12, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, attention_bias=False, attention_dropout=0.0, hidden_act="silu",
        layer_types=["sliding_attention", "full_attention"], max_position_embeddings=32,
        sliding_window=3, rope_theta=10000, rope_scaling=None, _attn_implementation="sdpa",
        rms_norm_eps=1e-6, audio_acoustic_hidden_dim=4,
    )
    config._attn_implementation = "sdpa"
    decoder = AceStepDiTModel(config).eval().requires_grad_(False)
    for name, parameter in decoder.named_parameters():
        if name.endswith("scale_shift_table"):
            parameter.normal_(std=0.1)
    return decoder


class TestSampling(unittest.TestCase):
    """Protect cache behavior and the frozen-weight condition optimization."""

    def setUp(self) -> None:
        """Use deterministic dimensions for the reduced model."""
        torch.manual_seed(1234)
        self.decoder = tiny_decoder()
        self.raw = torch.randn(1, 1, 16)
        self.mask = torch.ones(1, 1, dtype=torch.bool)
        self.inputs = Conditioning(
            self.decoder, torch.randn(1, 3, 16), torch.randn(1, 4, 16),
            torch.randn(1, 1, 16), torch.randn(2, 8, 8), self.raw, self.mask,
            torch.randn_like(self.raw),
        )

    def test_key_value_reuse(self) -> None:
        """A cached solver sees only the first condition. Fresh probes see later changes."""
        cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
        x = torch.randn(1, 8, 4)
        time = torch.tensor(0.8)
        first, _ = self.inputs.predict(x, time, self.raw, cache)
        stale, _ = self.inputs.predict(x, time, -self.raw, cache)
        fresh, _ = self.inputs.predict(x, time, -self.raw, None)
        self.assertTrue(torch.equal(first, stale))
        self.assertFalse(torch.equal(first, fresh))

    def test_project(self) -> None:
        """Projection is masked, one-dimensional and safe at a zero displacement."""
        q = torch.tensor([[[0.0, 2.0], [1.0, 0.0]]])
        valid = torch.tensor([[True, False]])
        gradient = torch.ones_like(q)
        expected = torch.tensor([[[0.0, 1.0], [0.0, 0.0]]])
        torch.testing.assert_close(project(gradient, q, valid), expected)
        self.assertEqual(project(gradient, q * 0, valid).abs().sum().item(), 0)

    @patch("r2sing.sampling.STEPS", 4)
    @patch("r2sing.sampling.trange", lambda n, **kw: range(n))
    def test_determinism_and_frozen_parameters(self) -> None:
        """Exercise both sampler policies and check that gradients stay local."""
        h = self.raw + self.inputs.direction
        first = sample(self.inputs, h, 0.2, 1234, refresh_kv=False)
        again = sample(self.inputs, h, 0.2, 1234, refresh_kv=False)
        fresh = sample(self.inputs, h, 0.2, 1234, refresh_kv=True)
        self.assertTrue(torch.equal(first, again))
        self.assertFalse(torch.equal(first, fresh))
        self.assertTrue(all(p.grad is None for p in self.decoder.parameters()))


class TestReward(unittest.TestCase):
    """Verify the two-term inference objective and its mask."""

    def test_temporal_and_preservation(self) -> None:
        """Penalize displacement only at valid timbre positions."""
        clean = torch.tensor([[[0.0, 1.0], [2.0, 1.0]]])
        current = torch.tensor([[[0.0, 2.0], [1.0, 0.0]]], requires_grad=True)
        valid = torch.tensor([[True, False]])
        score = reward(clean, current, torch.zeros_like(current), valid)
        self.assertAlmostEqual(score.item(), 1.8)
        gradient, = torch.autograd.grad(score, current)
        torch.testing.assert_close(gradient, torch.tensor([[[0.0, -0.2], [0.0, 0.0]]]))


class TestInputs(unittest.TestCase):
    """Validate portable model inputs and prevent unsafe file names."""

    def test_prior_and_prompt(self) -> None:
        """Validate a temporary synthetic prior and prompt punctuation."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prior.safetensors"
            with self.assertRaisesRegex(FileNotFoundError, "r2sing.extract"):
                load_prior(path)
            save_file({"condition": torch.ones(1, 2048), "mask": torch.tensor([True])}, path)
            self.assertEqual(load_prior(path)["condition"].shape, (1, 2048))
            save_file({"data": torch.ones(1)}, path)
            with self.assertRaisesRegex(ValueError, "r2sing.extract"):
                load_prior(path)
        caption, lyrics = prompts({"caption": "rock", "lyrics": "风", "bpm": 160, "language": "zh"})
        self.assertIn("- bpm: 160\n- timesignature: 4\n", caption)
        self.assertTrue(caption.endswith("- duration: 30 seconds\n<|endoftext|>\n"))
        self.assertEqual(lyrics, "# Languages\nzh\n\n# Lyric\n风<|endoftext|>")

    def test_no_implicit_prior(self) -> None:
        """The CLI cannot fall back to a bundled or cached feature."""
        argv = ["r2sing.generate", "--input-json", "items.json", "--checkpoints", "models"]
        with patch("sys.argv", argv), patch("sys.stderr"), self.assertRaises(SystemExit):
            arguments()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "my.safetensors"
            argv += ["--prior", str(path)]
            with patch("sys.argv", argv), patch("sys.stderr"), self.assertRaises(SystemExit):
                arguments()
            path.touch()
            with patch("sys.argv", argv):
                self.assertEqual(arguments().prior, path)

    def test_relative_path_and_invalid_id(self) -> None:
        """One relative reference works from any cwd, and paths cannot be used as IDs."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "requests.json"
            reference = path.with_name("audio.wav")
            reference.touch()
            row = dict(prompt_id="a", reference_audio="audio.wav", lyrics="wind", caption="jazz")
            args = argparse.Namespace(input_json=path, limit=None)
            path.write_text(json.dumps([row]))
            self.assertEqual(records(args)[0]["reference_audio"], str(reference))
            for bad in ([row, row], [dict(row, prompt_id="../hidden")]):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    records(args)

    def test_reference_channels_and_silence(self) -> None:
        """Repeat short mono speech to 30 seconds and reject silence."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clip.wav"
            sf.write(path, torch.linspace(-0.5, 0.5, 4000).numpy(), 16000)
            seed_inference(1234)
            wave = read_reference(path)
            self.assertEqual(wave.shape, (2, RATE * 30))
            self.assertTrue(torch.equal(wave[0], wave[1]))
            sf.write(path, torch.zeros(4000).numpy(), 16000)
            with self.assertRaisesRegex(ValueError, "Silent"):
                read_reference(path)

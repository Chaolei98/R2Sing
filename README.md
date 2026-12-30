# R²Sing

**[One Voice, Unlimited Singing — Zero-Shot Speech-Based Singing Voice Cloning](https://arxiv.org/abs/2612.10275)** (AAAI 2027)

R²Sing generates a 30-second stereo song from a speech recording, lyrics and a style caption. It uses frozen ACE-Step 1.5 XL-SFT and updates the timbre condition during inference. It requires no target-speaker singing, melody score or fine-tuning.

## 1. Data

### What you need

| Input                     | Where to get it and how to use it                                                                                                                     |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Paired speech and singing | Obtain the Chinese and English WAVs from [GTSinger](https://huggingface.co/datasets/GTSinger/GTSinger/tree/main). Preserve the original folder names. |
| Target voice              | Record a single speaker or obtain permission to synthesize their voice. Use a clear mono or stereo WAV or FLAC file.                                  |
| Lyrics                    | Prepare your own UTF-8 text with section tags such as `[verse]` and `[chorus]`. Choose lines that fit in 30 seconds.                                  |
| Music description         | Supply a caption describing the style, instruments and vocal delivery. Use `en` or `zh` for the lyric language.                                       |

## 2. Set up the environment

Run all commands from the directory containing this README, in the same Bash session. Reserve about 22 GB for the checkpoints, plus space for the data and generated audio.

Keep all downloads, the Python environment and generated files in a workspace outside the repository. You can replace the first path with another location.

```bash
export R2SING_HOME="$HOME/r2sing-work"
mkdir -p "$R2SING_HOME"/{upstream,checkpoints,data,inputs,priors,outputs}
python3.10 -m venv "$R2SING_HOME/venv"
source "$R2SING_HOME/venv/bin/activate"
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## 3. Obtain the official model code and weights

The [ACE-Step XL-SFT repository](https://huggingface.co/ACE-Music/acestep-v15-xl-sft/tree/main) provides the model implementation and checkpoint. Download the three Python files to a separate directory named `ace_xl`. R²Sing imports the encoder, decoder and guidance functions from this directory. Review the pinned upstream files before importing them.

```bash
hf download ACE-Music/acestep-v15-xl-sft \
  --revision d06de46b4622f781cf07f4a013a67d591ca52819 \
  --include 'configuration_acestep_v15.py' 'modeling_acestep_v15_xl_base.py' 'apg_guidance.py' \
  --local-dir "$R2SING_HOME/upstream/ace_xl"
```

Download the XL-SFT weights and the [official VAE and Qwen3 text encoder](https://huggingface.co/ACE-Music/Ace-Step1.5/tree/19671f406d603126926c1b7e2adc169acbcade22). The music language model is unnecessary. 

```bash
hf download ACE-Music/acestep-v15-xl-sft \
  --revision d06de46b4622f781cf07f4a013a67d591ca52819 \
  --include 'config.json' 'model.safetensors.index.json' 'model-*.safetensors' 'silence_latent.pt' \
  --local-dir "$R2SING_HOME/checkpoints/acestep-v15-xl-sft"

hf download ACE-Music/Ace-Step1.5 \
  --revision 19671f406d603126926c1b7e2adc169acbcade22 \
  --include 'Qwen3-Embedding-0.6B/*' 'vae/*' \
  --local-dir "$R2SING_HOME/checkpoints"
```

Run this block now and each time you open a new shell. Use the same workspace path you chose in section 2.

```bash
export R2SING_HOME="$HOME/r2sing-work"
source "$R2SING_HOME/venv/bin/activate"
export PYTHONPATH="$R2SING_HOME/upstream${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from ace_xl.modeling_acestep_v15_xl_base import AceStepDiTModel, AceStepTimbreEncoder'
```

## 4. Compute the prior locally

Read the [GTSinger dataset terms](https://huggingface.co/datasets/GTSinger/GTSinger/blob/main/dataset_license.md) before obtaining the data.

```bash
hf download GTSinger/GTSinger --repo-type dataset \
  --include 'Chinese/*.wav' 'English/*.wav' \
  --local-dir "$R2SING_HOME/data/GTSinger"

python -m r2sing.extract --data "$R2SING_HOME/data/GTSinger" --count-only
```

Check that the scan finds **9,006 pairs from five singers** before starting the full extraction. The loader matches filenames in `Paired_Speech_Group` to sibling singing groups, including `Control_Group`, under the same song.

```text
GTSinger/
├── Chinese/<singer>/<technique>/<song>/Paired_Speech_Group/<segment>.wav
├── Chinese/<singer>/<technique>/<song>/Control_Group/<segment>.wav
└── English/  (same layout)
```

Run the following command once. It reads both recordings in each pair with the frozen VAE and timbre encoder and writes one local aggregate. No individual recording features are saved.

```bash
CUDA_VISIBLE_DEVICES=0 python -m r2sing.extract \
  --data "$R2SING_HOME/data/GTSinger" \
  --checkpoints "$R2SING_HOME/checkpoints" \
  --output "$R2SING_HOME/priors/rank1.safetensors" --seed 1234
```

The next step requires this file via `--prior`. To recompute it, choose a new output name.

## 5. Generate a song

Save your speech recording as `$R2SING_HOME/inputs/reference.wav` and lyrics  
as `$R2SING_HOME/inputs/lyrics.txt`. Run the command from the R²Sing root.

```bash
CUDA_VISIBLE_DEVICES=0 python -m r2sing.generate \
  --checkpoints "$R2SING_HOME/checkpoints" \
  --prior "$R2SING_HOME/priors/rank1.safetensors" \
  --reference "$R2SING_HOME/inputs/reference.wav" \
  --lyrics "$R2SING_HOME/inputs/lyrics.txt" \
  --caption "Warm acoustic pop, fingerpicked guitar, soft drums and an intimate lead vocal" \
  --language en --seed 1234 --output-dir "$R2SING_HOME/outputs/demo"
```

Listen to **`$R2SING_HOME/outputs/demo/sample.wav`**. The output is a 48 kHz stereo floating-point WAV with a peak of −1 dBFS. For Chinese lyrics use `--language zh`. Choose a fresh output directory for a new run.

### Batch generation

Create `$R2SING_HOME/inputs/requests.json` as a UTF-8 JSON array. Each object should contain the following fields. Paths are relative to that JSON file.

| Field             | Value                                                                                |
| ----------------- | ------------------------------------------------------------------------------------ |
| `prompt_id`       | A unique filename stem containing letters A–Z or a–z, digits, underscores or hyphens |
| `reference_audio` | Path to your WAV or FLAC recording                                                   |
| `vocal_language`  | `en` or `zh`                                                                         |
| `caption`         | Your style description                                                               |
| `lyrics`          | The lyrics as a string with line breaks escaped as `\n`                              |

Optional fields are `bpm`, `keyscale` and `timesignature` (default `"4"`).

```bash
CUDA_VISIBLE_DEVICES=0 python -m r2sing.generate \
  --checkpoints "$R2SING_HOME/checkpoints" \
  --prior "$R2SING_HOME/priors/rank1.safetensors" \
  --input-json "$R2SING_HOME/inputs/requests.json" --limit 1 \
  --seed 1234 --output-dir "$R2SING_HOME/outputs/preview"
```

The output is named `<prompt_id>.wav`. Remove `--limit 1` and choose a new output directory to process the entire array.

## Credits

R²Sing uses [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5) and [GTSinger](https://arxiv.org/abs/2409.13832). See the upstream [MIT notice](licenses/ACE-Step-MIT.txt) and [Apache 2.0 terms](licenses/Apache-2.0.txt). Consult the original providers for model and data usage conditions. Use only authorized recordings and lyrics.

```
@article{han2026one,
  title={One Voice, Unlimited Singing: Zero-Shot Speech-Based Singing Voice Cloning},
  author={Han, Chaolei and Wang, Hongsong and Zhang, Lei and Gui, Jie},
  journal={AAAI Conference on Artificial Intelligence},
  year={2027}
}

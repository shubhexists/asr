# ars — from-scratch ASR

An automatic speech recognition model trained from scratch on Apple Silicon
(MPS backend), on LibriSpeech.

## Architecture

**Encoder** (`src/zipformer.py`) — Zipformer-inspired 5-stage U-Net over time:
full-res → half-res → quarter-res (bottleneck) → half-res → full-res, with
additive skip connections between matching resolutions. Downsampling the middle
stages fits more layers into the same compute budget. Each stage is a stack of

**Frontend** (`src/model.py`) — log-mel fbank (80 mels) → per-utterance
mean/var normalization → SpecAugment, computed on-the-fly.

**Loss** (`src/model.py`) — hybrid CR-CTC + attention:
- Two SpecAugmented views of each utterance are stacked on the batch dimension
  for a single encoder pass, then split. Each gets its own CTC loss, plus a
  symmetric KL consistency loss between the two views (CR-CTC, arXiv:2410.05101).
- An attention decoder (`src/decoder.py`, standard Transformer decoder) consumes
  one view and is trained with cross-entropy.
- Total loss weights CTC, attention, and consistency terms (see config).

**Tokenizer** (`src/tokenizer.py`) — SentencePiece BPE, fixed special ids:
`<pad>=0` (also the CTC blank), `<unk>=1`, `<bos>=2`, `<eos>=3`,
`<spk_change>=4`, regular pieces from 5.

## Model

~29M params at `vocab_size=5000`: `d_model=256`, 14 encoder layers across the
5 U-Net stages, 4-layer attention decoder. Full config in
`configs/zipformer_s.yaml`.

Decoding (`src/evaluate.py`) reports WER for both greedy CTC and greedy
attention-decoder paths.

> `torch.nn.functional.ctc_loss` has no MPS kernel, so the training and eval
> scripts set `PYTORCH_ENABLE_MPS_FALLBACK=1` to run that one op on CPU.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Extract LibriSpeech from [openslr.org/resources/12](https://www.openslr.org/resources/12/)
into `data/`, giving torchaudio's expected layout:

```
data/LibriSpeech/<split>/<speaker>/<chapter>/<speaker>-<chapter>-<utterance>.flac
data/LibriSpeech/<split>/<speaker>/<chapter>/<speaker>-<chapter>.trans.txt
```

The config defaults to `train-clean-100` for training and `dev-clean` for
validation.

## Usage

```bash
# 1. Train the tokenizer
python -m scripts.prepare_tokenizer --librispeech-root data --splits train-clean-100 \
    --vocab-size 5000 --out configs/tokenizer

# 2. Train (add --resume checkpoints/latest.pt to continue; tensorboard --logdir logs)
python -m src.train --config configs/zipformer_s.yaml

# 3. Evaluate WER
python -m src.evaluate --config configs/zipformer_s.yaml \
    --checkpoint checkpoints/latest.pt --split test-clean

# Transcribe a single file
python -m scripts.transcribe --config configs/zipformer_s.yaml \
    --checkpoint checkpoints/latest.pt --audio /path/to/clip.wav
```

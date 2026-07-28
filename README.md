# Assignment 3 — Image Captioning

Vision–Language model that generates a caption for a photo, scored by
BLEU-4 on the Kaggle leaderboard. Full brief in `docs/ASSIGNMENT.md`;
project-specific rules and hard constraints in `CLAUDE.md`.

This branch: **LSTM sequence-model variant.** The assignment allows either a
from-scratch Transformer or a from-scratch LSTM as the sequence-modelling
component; this branch builds the LSTM path.

## Architecture

```
image -> EfficientNet-B0 (pretrained, frozen for the first 3 epochs) -> 49 image tokens (7x7 grid)
      -> linear projection (dimension-matching only, not a sequence-model layer)
      -> LSTM decoder, from scratch, with attention over the 49 tokens  <- caption[:, :-1]
      -> predicts caption[:, 1:]
```

- CNN backbone: EfficientNet-B0 `.features` only (no classifier head),
  **4,007,548 parameters** — under the 6M hard limit.
- LSTM cell is hand-written (`LSTMCellScratch`) — no `torch.nn.LSTM`,
  no `torch.nn.LSTMCell`. 2 layers (hard limit: ≤ 8).
- Attention over the image tokens at every decoding step reuses
  `MultiHeadAttention` — the assignment's "an attention mechanism may be
  added" option for the LSTM path.
- No separate Transformer encoder: the brief frames Transformer-vs-LSTM as
  an either/or choice for the whole sequence-modelling stage, so this
  variant follows the classic "Show, Attend and Tell" shape rather than
  keeping half the Transformer.
- Data augmentation (random crop, flip, colour jitter, rotation) on the
  training split only; validation/test transforms are deterministic
  (resize + center-crop).

Everything — data pipeline, model, training loop, inference, BLEU-4 eval —
lives in one notebook: **`notebooks/lstm_variant.ipynb`**. There is no
`src/` package; the notebook is the source of truth, organized into
`## Part N` sections that run top to bottom.

## Setup

The host machine's system Python was too new (3.14) for PyTorch's CUDA
wheels, which silently fell back to CPU-only. This project uses a
project-local virtualenv on Python 3.11 instead, fetched via `uv` (no
system/apt changes, no sudo needed):

```bash
uv python install 3.11
uv venv --python 3.11 .venv
source .venv/bin/activate

uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install pandas pillow numpy matplotlib nltk tqdm jupyter ipykernel

python -m ipykernel install --user --name=asgn3 --display-name="assignment3 (py3.11+cu130)"
```

Or, to reproduce the exact pinned environment:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m ipykernel install --user --name=asgn3 --display-name="assignment3 (py3.11+cu130)"
```

Verify GPU is actually being used:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Running

1. Place data under `data/` (already `.gitignore`d): `train_captions.csv`,
   `train_images/train_images/`, `test_images/test_images/`.
2. Start Jupyter (`jupyter lab` or `jupyter notebook`), open
   `notebooks/lstm_variant.ipynb`, select the **asgn3** kernel.
3. Run top to bottom:
   - **Part 0-1** — config + data pipeline (vocab, split, augmentation).
     Builds `artifacts/vocab.json`.
   - **Part 2** — shared components (`MultiHeadAttention`, `CNNBackbone`).
   - **Part 3** — LSTM decoder + full model, with a shape-only smoke test.
   - **Part 4** — training loop. **4.1** is a cheap smoke test (3 epochs on
     256 samples, ~25s) that only checks the loss goes down and estimates
     full-epoch time (~15 min/epoch measured on a 4GB laptop GPU — the LSTM
     decodes one token at a time, so it can't parallelize across the
     sequence length the way the Transformer does). **4.2** is the real
     training run (`cfg.num_epochs`, full dataset) — the long-running cell —
     and writes the best checkpoint to `artifacts/best_model_lstm.pt` plus
     `artifacts/training_history_lstm.csv`.
   - **Part 5** — inference: uncomment `generate_submission(...)` once a
     checkpoint exists, to produce `submission_lstm.csv`.
   - **Part 6** — uncomment `evaluate_bleu4(...)` for a local BLEU-4 estimate
     on the validation split.
   - **Part 7** — qualitative check (predicted vs. reference captions on a
     few validation images).
   - **Part 8** — comparison table vs. the Transformer variant.

**Important:** every output path (checkpoint, history CSV, submission CSV)
in this notebook is suffixed `_lstm` specifically so it can never collide
with a Transformer-variant notebook's files if one is reintroduced on this
branch later — a filename collision here previously overwrote a real
trained checkpoint (see `docs/NOTES.md`). Double-check any new save path
follows the same convention.

## Project layout

```
CLAUDE.md                       hard constraints + project conventions
docs/ASSIGNMENT.md               the assignment brief
docs/NOTES.md                    running decision log (why, not just what)
notebooks/lstm_variant.ipynb     the entire project: data -> model -> train -> infer -> eval
artifacts/                       vocab.json, best_model_lstm.pt, training_history_lstm.csv (generated, gitignored)
data/                            train/test images + captions csv (gitignored)
requirements.txt                 pinned environment (uv pip freeze)
```

## Notes

See `docs/NOTES.md` for the reasoning behind non-obvious decisions
(environment setup, image-level train/val split, mask conventions, backbone
freeze schedule, the LSTM-vs-Transformer design choice, etc.) as they were
made.

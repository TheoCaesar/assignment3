# Assignment 3 — Image Captioning

Vision–Language model that generates a caption for a photo, scored by
BLEU-4 on the Kaggle leaderboard. Full brief in `docs/ASSIGNMENT.md`;
project-specific rules and hard constraints in `CLAUDE.md`.

## Architecture

```
image -> EfficientNet-B0 (pretrained, frozen for the first 3 epochs) -> 49 image tokens (7x7 grid)
      -> Transformer encoder (2 layers, from scratch)
      -> Transformer decoder (3 layers, from scratch)  <- caption[:, :-1]
      -> predicts caption[:, 1:]
```

- CNN backbone: EfficientNet-B0 `.features` only (no classifier head),
  **4,007,548 parameters** — under the 6M hard limit.
- Encoder/decoder attention is hand-written (`MultiHeadAttention` class) —
  no `torch.nn.Transformer*`, no `F.scaled_dot_product_attention`.
- Data augmentation (random crop, flip, colour jitter, rotation) on the
  training split only; validation/test transforms are deterministic
  (resize + center-crop).

Everything — data pipeline, model, training loop, inference, BLEU-4 eval —
lives in one notebook: **`notebooks/assignment3.ipynb`**. There is no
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
   `notebooks/assignment3.ipynb`, select the **asgn3** kernel.
3. Run top to bottom:
   - **Part 0-1** — config + data pipeline (vocab, split, augmentation).
     Builds `artifacts/vocab.json`.
   - **Part 2** — model definition + a shape-only smoke test (no training).
   - **Part 3** — training loop. **3.1** is a cheap smoke test (3 epochs on
     256 samples) that only checks the loss goes down. **3.2** is the real
     training run (`cfg.num_epochs`, full dataset) — this is the
     long-running cell (hours, not minutes, on a small/laptop GPU) and
     writes the best checkpoint to `artifacts/best_model.pt` plus
     `artifacts/training_history.csv`.
   - **Part 4** — inference: uncomment `generate_submission(...)` once a
     checkpoint exists, to produce `submission.csv` (`Id,Caption`, one row
     per test image).
   - **Part 5** — uncomment `evaluate_bleu4(...)` to get a local BLEU-4
     estimate on the validation split before spending one of Kaggle's
     5-per-day submissions.

## Project layout

```
CLAUDE.md                     hard constraints + project conventions
docs/ASSIGNMENT.md             the assignment brief
docs/NOTES.md                  running decision log (why, not just what)
notebooks/assignment3.ipynb    the entire project: data -> model -> train -> infer -> eval
artifacts/                     vocab.json, best_model.pt, training_history.csv (generated, gitignored)
data/                          train/test images + captions csv (gitignored)
requirements.txt                pinned environment (uv pip freeze)
```

## Notes

See `docs/NOTES.md` for the reasoning behind non-obvious decisions
(environment setup, image-level train/val split, mask conventions, backbone
freeze schedule, etc.) as they were made.

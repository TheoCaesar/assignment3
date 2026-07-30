# Process Notes

Running log of decisions made during this project, in plain language, for
replication purposes. Newest entries at the bottom.

## 2026-07-27 — Environment setup

**What:** Created a project-local virtualenv (`.venv`) using Python 3.11
(fetched via `uv python install 3.11`), instead of the system Python 3.14.
Installed `torch==2.13.0+cu130` / `torchvision==0.28.0+cu130` from the
`cu130` PyTorch wheel index, plus pandas, pillow, matplotlib, nltk, tqdm,
jupyter/ipykernel, scikit-learn. Registered a Jupyter kernel named `asgn3`.

**Why:** The machine's WSL Ubuntu (26.04) ships only Python 3.14 system-wide.
PyTorch's official CUDA-enabled wheels do not yet build for 3.14, so `pip
install torch` under the system interpreter silently resolves to a CPU-only
build — this is why GPU training didn't work previously. Python 3.11 has
full PyTorch CUDA wheel support. The GPU is an NVIDIA T600 Laptop (4GB VRAM,
driver supports up to CUDA 13.2); `cu130` wheels were chosen over the newer
`cu132` index since 13.0 is the more established/tested build and the driver
is backward-compatible with it.

**Verified:** `torch.cuda.is_available()` returns `True`, device reports as
`NVIDIA T600 Laptop GPU`, and a test matmul ran on GPU successfully.

**How to reproduce:**
```bash
uv python install 3.11
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install pandas pillow numpy matplotlib nltk tqdm jupyter ipykernel scikit-learn
python -m ipykernel install --user --name=asgn3 --display-name="assignment3 (py3.11+cu130)"
uv pip freeze > requirements.txt
```

**Note on VRAM:** 4GB is small. Expect to need small batch sizes and possibly
gradient accumulation once training starts — flagged here so it isn't a
surprise later.

## 2026-07-27 — Trimmed requirements.txt

**What:** Removed `scikit-learn`, `scipy`, `joblib`, `threadpoolctl`, `nbclient`,
`nbconvert` from the venv and regenerated `requirements.txt` (143 -> 137 lines).
Kept the full `jupyter` metapackage (JupyterLab, notebook server, etc.).

**Why:** `scikit-learn`/`scipy` were installed speculatively and nothing in
`src/` or the notebooks actually imports them — the train/val split is
hand-rolled in `src/data.py` and BLEU-4 will come from `nltk`. `nbclient`/
`nbconvert` were only used by the assistant to headlessly execute a notebook
for verification, not part of the normal workflow. `jupyter` was kept in full
(not trimmed to just `ipykernel`) because notebooks here are run via the
browser-based Jupyter UI, which needs the full server/lab stack.

## 2026-07-27 — Moved from `src/*.py` to a single notebook

**What:** Deleted `src/` (the `data.py` module) and the split
`01_data_pipeline.ipynb`. Everything now lives in one notebook,
`notebooks/assignment3.ipynb`, organized into `## Part N` markdown sections:
data pipeline, model, (next: training, inference, BLEU-4 eval).

**Why:** Owner's explicit preference — wants everything maintained directly
in the notebook rather than split across `.py` modules, so each stage can be
run and inspected as cells rather than needing to jump between files. A
single notebook also makes "run top to bottom to replicate" literal.

**Verified:** Executed the full notebook headlessly
(`jupyter nbconvert --execute`) after writing the model section. Backbone:
4,007,548 params (< 6M limit). A real batch flows through
`encode`/`decode` on GPU with the correct output shape
`(batch, seq_len-1, vocab_size)`. Total model params: 11,372,230; trainable
with backbone frozen: 7,364,682.

## 2026-07-27 — Training loop, inference, and BLEU-4 eval added (Parts 3-5)

**What:** Added the training loop (two AdamW param groups at 10x LR split,
backbone freeze/unfreeze schedule, fp16 autocast + GradScaler, grad
clipping, best-checkpoint saving to `artifacts/best_model.pt`), greedy
decoding + `submission.csv` writer, and a local BLEU-4 evaluator (`nltk`,
smoothed) over the validation split.

**Why:** Same reasoning as `CLAUDE.md`'s stated gotchas — frozen backbone for
`cfg.freeze_backbone_epochs` epochs so the randomly-initialized decoder's
early huge gradients don't wreck pretrained ImageNet features; 10x smaller
backbone LR once unfrozen for the same reason on a smaller scale. Local
BLEU-4 exists so we're not burning one of the 5 daily Kaggle submissions to
find out the pipeline is broken.

**Verified (smoke test, not real training):** Ran 3 epochs on a 256-sample
subset — train loss 7.85 -> 6.70 -> 6.07, val loss 7.10 -> 6.44 -> 5.99, i.e.
loss decreases as expected and nothing is mechanically broken. Also verified
the inference and BLEU-4 cells run end-to-end without error using a
throwaway 1-gradient-step model (never saved) — submission CSV wrote all
2000 test rows with correct `Id,Caption` columns, and `evaluate_bleu4` ran
without error on a val subset (score ~0, expected — the model had one
gradient step, so this only checks the code path, not caption quality).

**Not yet done:** the real full-dataset training run (Part 3.2,
`cfg.num_epochs=20`) has **not** been executed — the smoke test measured
~12-18 min/epoch on the full 5482-image training set (two timing runs
varied: 1108s vs 736s per epoch, likely OS file-cache warm-up on the second
run), which would put a full 20-epoch run at roughly 4-6 hours. Left for a
deliberate run rather than launched automatically, since it's long-running
and eats real GPU time. Once it completes, uncomment the
`generate_submission(...)` and `evaluate_bleu4(...)` calls in Parts 4-5 to
get a real submission and a real BLEU-4 estimate before spending a Kaggle
submission.

## 2026-07-28 — Full training run complete: BLEU-4 = 0.2044

**What:** Ran the real 20-epoch training in the background
(`jupyter nbconvert --execute`, ~3 hours). Val loss bottomed out at epoch 13
(`val_loss=2.667`) and crept back up afterward (2.673 -> 2.725 by epoch 19)
while train loss kept falling — checkpointing saved the epoch-13 weights,
not the last epoch, so `artifacts/best_model.pt` is the epoch-13 checkpoint.
That upward creep starts right where the backbone unfreezes (epoch 3 was
the last frozen epoch; degradation shows up a few epochs after unfreezing),
consistent with the backbone starting to overfit/drift once its 10x-smaller
LR is still enough to move it away from the val-optimal point over many
epochs — a candidate thing to tune later (e.g. unfreeze later, or stop
earlier).

Restructured Part 4 to load `best_model.pt` explicitly at the top (rather
than relying on the in-memory `model` from Part 3.2 in the same kernel
session) — makes inference reproducible from a fresh kernel without
re-running training. Removed the duplicate `load_checkpoint` from Part 6
since Part 4 already does it; Part 6 now just reuses `model`/`vocab`.

**Result:** `submission.csv` written (2000 rows, `Id,Caption`, verified
format). **BLEU-4 on the 609-image validation split: 0.2044.** Qualitative
spot-check (6 random val images) shows coherent, plausible captions — not
just copying frequent training phrases.

**Why this matters for methodology writeup:** the val-loss-vs-BLEU curve
(training_history.csv) plus the epoch-13 best-checkpoint behavior is good
evidence for the "explain your methodology" grading criterion — it shows
the freeze/unfreeze schedule doing exactly what it was designed to do
(stabilize early training) and then shows the natural next failure mode
(mild overfitting after unfreeze) that a future iteration could address.

**Not yet done:** haven't actually clicked "Submit Prediction" on Kaggle —
that's a manual step for the user, not something to automate.

## 2026-07-28 — LSTM variant notebook (comparison, not the graded submission)

**What:** Added `notebooks/lstm_variant.ipynb`, a separate self-contained
notebook building the assignment's alternate allowed path — a from-scratch
LSTM decoder (`LSTMCellScratch`, no `torch.nn.LSTM`/`LSTMCell`, 2 layers,
attention over the 49 image tokens at each step, hidden/cell state seeded
from mean-pooled image features rather than zeros) — for architecture
comparison against the graded Transformer submission.

**Why a separate notebook, not a branch or a section in `assignment3.ipynb`:**
owner's preference, to keep the graded Transformer deliverable untouched.
Also chose to drop the Transformer *encoder* for this variant (CNN feeds the
LSTM's attention directly) rather than keep it and only swap the decoder --
the assignment frames Transformer-vs-LSTM as an either/or choice for the
whole sequence-modelling stage, so keeping half the Transformer would blur
the comparison. `build_optimizer`/`run_epoch` from the Transformer notebook
are reused completely unchanged (both are generic over `model.backbone` /
`model(images, captions_in)`).

**Incident: overwrote the Transformer's real checkpoint.** The LSTM training
cell was adapted from the Transformer notebook's Part 3.2 by swapping the
model class name only — missed that the checkpoint/history save paths were
still the shared `artifacts/best_model.pt` / `training_history.csv`. Ran it
in the background; by epoch 5 it had overwritten `best_model.pt` (the real
trained Transformer weights, epoch 13, val_loss=2.667) five times over with
LSTM checkpoints.

**Damage:** the actual trained Transformer weight tensors are gone --
retraining (~3h) is the only way to get them back, the logged numbers don't
let you reconstruct learned parameters. **Not lost:** `submission.csv` (already
generated beforehand, untouched), `training_history.csv` (the Transformer's
per-epoch log -- the overwrite only happens at the *end* of the training
loop, and the process was killed at epoch 5 of the LSTM run, before that
line ever executed), and obviously the Transformer notebook/code itself.

**Fix:** killed the running job immediately on discovery. Renamed the
already-overwritten file to `artifacts/best_model_lstm.pt` (it's a genuine,
if very early, LSTM checkpoint -- epoch 5, val_loss=3.242 -- not garbage, just
misnamed) rather than deleting it. Corrected the LSTM notebook's save paths
to `best_model_lstm.pt` / `training_history_lstm.csv` so the two variants
can never collide again. Defensively backed up `training_history.csv` to
`training_history_transformer_BACKUP.csv` as soon as the mistake was caught
(turned out not to be necessary, but was the right thing to do under
uncertainty about what had already been overwritten).

**Status: paused, not yet retrained.** Owner chose to fix the bug now and
decide separately when to (a) retrain the Transformer to regenerate
`best_model.pt`, and (b) restart the LSTM full training run. Both are ready
to go, neither is running.

**Lesson for future checkpoint/artifact paths in this project:** when
adapting a training cell for a new model variant, treat every output path
(checkpoint, history CSV, submission CSV) as a value to double-check
explicitly, not just the model class name -- a partial find-and-replace is
exactly how a shared filename slips through.

## 2026-07-28 — Cleared the Transformer notebook from this branch

**What:** Deleted `notebooks/assignment3.ipynb`, `submission.csv`,
`artifacts/training_history.csv`,
`artifacts/training_history_transformer_BACKUP.csv`, and the Transformer's
three qualitative-check PNGs (`batch_preview.png`, `qualitative_check.png`,
`val_samples_2.png`). Kept `artifacts/vocab.json` (shared -- same seed/csv,
regenerated identically by either notebook) and `artifacts/best_model_lstm.pt`.
Rewrote `README.md` to describe the LSTM variant as this branch's project,
rather than leave it pointing at a now-deleted notebook.

**Why:** Owner's explicit instruction -- this branch (`dev`) is scoped to the
LSTM variant only going forward. Nothing in the project was committed to git
at the time, so this was a permanent working-tree deletion, not a git
history operation; owner confirmed that tradeoff explicitly (including
deleting `submission.csv`, the actual Kaggle deliverable) before it happened.

**Not touched:** `CLAUDE.md` -- its hard constraints (backbone <6M params,
no `nn.LSTM`/`LSTMCell`, layer-count ceilings, augmentation requirement,
etc.) apply to either sequence-modelling path, not just the Transformer one,
so it wasn't "Transformer-specific" content to clear. Flagged this
distinction rather than silently deciding it; revisit if the intent was
actually to rewrite `CLAUDE.md`'s architecture framing too.

**Net effect:** the BLEU-4=0.2044 / val_loss=2.667 Transformer results still
exist as numbers earlier in this log and in the conversation that produced
them, but the actual trained weights, notebook, and submission file for that
path no longer exist in this working tree. Regenerating any of it means
rebuilding the notebook from scratch, not just retraining.

## 2026-07-28 — Added beam search decoding (Part 5.1 / 6.1)

**What:** `beam_search_decode` (single image, `beam_size` candidate
sequences expanded each step, GNMT-style length-penalty normalization at the
end), plus `generate_submission_beam` and `evaluate_bleu4_beam` as beam
counterparts to the existing greedy versions.

**Why:** Cheapest available lever for caption quality -- doesn't need any
retraining, since it only changes how a trained model is decoded at
inference time. Greedy decoding commits to the single best token at each
step with no way to recover from an early bad choice; beam search keeps
several candidate continuations alive and picks the best-scoring complete
sequence.

**Why per-image, not batched like `greedy_decode`:** each image needs its
own independent set of beam_size candidates, expanded and pruned on their
own -- there's no shared "batch of images" structure the way there is for
greedy (one best token per image per step). Simpler to keep it a per-image
loop than to build a beam-size x batch-size joint tensor for what's a
one-off comparison run, not part of the training loop.

**Verified:** ran against the existing partial (epoch-5, val_loss=3.242)
LSTM checkpoint -- no errors, decode time ~0.05-0.27s/image (negligible).
Greedy BLEU-4 on the full 609-image val split: 0.1208 (this checkpoint is
only 5 epochs in, for context). Beam search (beam_size=5) on a 5-image
sample: 0.1378 -- directionally consistent with beam search helping, though
the sample is too small to call it conclusive; the real comparison happens
once Part 4.2's full training run has produced a properly-trained
checkpoint.

## 2026-07-28 — v2: deeper LSTM decoder (branch `v2_lstm_variant_2.1`)

**What:** `cfg.n_lstm_layers` 2 -> 4 (still under the <=8 hard limit).
Re-suffixed every output path with `_v2`
(`best_model_lstm_v2.pt`, `training_history_lstm_v2.csv`,
`submission_lstm_v2.csv`, `submission_lstm_v2_beam.csv`) so this branch's
artifacts can never collide with the 2-layer baseline's files still sitting
in `artifacts/` on disk -- `artifacts/` is gitignored, so it survives branch
checkouts untouched, which is exactly the collision class that overwrote a
real checkpoint once already (see the entry above this one).

**Why:** owner's explicit choice, to see whether more decoder depth helps,
as its own variant on its own branch (`v2_lstm_variant_2.1`, branched from
`v2_lstm_variant`).

**Verified:** shape smoke test passes (9,364,166 total params / 5,356,618
trainable frozen, vs. 8,313,542 / 4,305,994 for the 2-layer version).
3-epoch loss smoke test decreases (8.371 -> 7.424 train, 8.342 -> 6.805 val)
-- mechanics OK.

**Flagging before a real run:** epoch time roughly doubled --
~2136s/epoch estimated (~35 min) vs. ~912s/epoch for the 2-layer version.
A full 20-epoch run is now more like **~12 hours**, not ~5. Not started
without confirming that's an acceptable trade for the depth increase.

**Note:** the existing `artifacts/best_model_lstm.pt` (2-layer, epoch 5) is
not warm-start-compatible with this 4-layer model -- different number of
`decoder.cells` entries in the state dict. v2 needs training from scratch,
it can't resume from that checkpoint.

## 2026-07-30 — dialed back to a 3-layer decoder (middle ground)

**What:** `cfg.n_lstm_layers` 4 -> 3. Output paths changed from the `_v2`
suffix to `_3layer` (`best_model_lstm_3layer.pt`,
`training_history_lstm_3layer.csv`, `submission_lstm_3layer.csv`,
`submission_lstm_3layer_beam.csv`) -- same collision-avoidance reasoning as
before, since a 3-layer state dict can't overwrite the existing 4-layer
checkpoint safely either. `artifacts/best_model_lstm_v2.pt` (the 4-layer
checkpoint from the entry above) is left on disk untouched in case that
depth is worth revisiting.

**Why:** the 4-layer run's ~12hr/20-epoch estimate was flagged before
starting and never confirmed as worth it. 3 layers keeps some of the added
capacity over the original 2-layer baseline while (hopefully) staying closer
to that baseline's ~912s/epoch than the 4-layer version's ~2136s/epoch.

**Verified:** shape smoke test passes (8,838,854 total params / 4,831,306
trainable frozen -- between the 2-layer and 4-layer counts, as expected).
3-epoch loss smoke test decreases (8.372 -> 7.331 train, 8.346 -> 6.824 val)
-- mechanics OK, actually run in the notebook this time (not just described).

**Epoch-time estimate -- two measurements, real variance, not just
noise:** ran the same 3-epoch/256-sample smoke test twice back to back (once
as a standalone script, once as the notebook's own cell) and got
~869s/epoch and ~1582s/epoch respectively -- a ~1.8x spread on identical
code and data. Likely thermal throttling on the T600 laptop GPU (idle temp
was already 52C before either run) rather than a real difference in the
model. Treating the slower, notebook-recorded number as the planning
estimate to be conservative: **~1582s/epoch -> ~8.8 hours for the full
20-epoch run**, vs. ~5hr (2-layer) and ~12hr (4-layer). Confirms 3 layers is
a genuine middle ground on time, but the throttling means real elapsed time
on a full run could land anywhere in that ~869-1582s/epoch range depending
on how hot the laptop runs over hours, not just minutes.

**Not started:** the full training run (Part 4.2) still needs to be kicked
off deliberately -- not automatic just from updating the config.

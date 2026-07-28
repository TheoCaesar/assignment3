# CLAUDE.md

Project context for Claude Code. Read this before touching anything.

## What this project is

Coursework: **Assignment 3 — Image Captioning**. Build a Vision–Language model
that generates a caption for a photo, scored by **BLEU-4** on a Kaggle
leaderboard. Full spec in `docs/ASSIGNMENT.md`.

Architecture:

```
image → EfficientNet-B0 (pretrained, frozen early) → 49 image tokens (7×7 grid)
      → Transformer encoder (2 layers, from scratch)
      → Transformer decoder (3 layers, from scratch)  ← caption[:, :-1]
      → predicts caption[:, 1:]
```

## HARD CONSTRAINTS — never violate these

These are graded. Breaking one invalidates the submission.

1. **CNN backbone must have < 6M parameters.** EfficientNet-B0 features = 4.01M.
   
2. **The Transformer must be written from scratch.** Never import or suggest
   `torch.nn.Transformer`, `TransformerEncoder`, `TransformerDecoder`,
   `TransformerEncoderLayer`, `TransformerDecoderLayer`, or
   `F.scaled_dot_product_attention`. 
3. **No `torch.nn.LSTM` / `torch.nn.LSTMCell`** anywhere (we chose the
   Transformer path, but the ban still applies).
4. **≤ 4 attention layers in the encoder, ≤ 4 in the decoder.** Currently 2 and 3.
5. **Data augmentation is required** and must apply to the training split only.
   Validation and test transforms stay deterministic.
6. Allowed `torch.nn` building blocks: `Linear`, `LayerNorm`, `Embedding`,
   `Dropout`, `GELU`, `ModuleList`, `Parameter`, `CrossEntropyLoss`.



## Commands


<!-- ## Before the first run -->


## Working style for this project

- The owner is **new to deep learning** and is graded on *explanation and
  methodology*, not just leaderboard score. When changing something, say **why**
  in one or two plain sentences, and add a line to `docs/NOTES.md`.
- Prefer jupyter notebooks with cells that can be run and observed immediately.

## Known gotchas

- **Frozen CNN for the first 3 epochs** (`CFG.freeze_backbone_epochs`). The
  decoder starts random, so early gradients are huge and would wreck the
  pretrained ImageNet features. This is deliberate — don't "simplify" it away.
- **Two optimizer parameter groups.** The backbone uses a 10× smaller LR than
  the Transformer. Also deliberate.
- **Attention mask convention:** `True` means *may attend*. Masked positions are
  filled with `torch.finfo(dtype).min`, not `-inf`, because `-inf` produces NaNs
  under mixed precision.
- **The train/val split is by image, not by caption row.** Each image has 5
  captions; splitting by row leaks the same image into both sides and inflates
  validation BLEU.
- Kaggle allows **5 submissions per day**. Don't burn them on untested runs.

## Definition of done

`submission.csv` must be with exactly two columns, `Id` and `Caption`, one row per
test image, filenames unchanged, and the smoke test passes from a clean checkout.

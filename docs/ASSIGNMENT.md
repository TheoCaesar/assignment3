# Assignment 3 — Image Captioning (the brief)

## Task

Build a Vision–Language model (VLM) that combines a vision model (CNN) with a
sequence model (Transformer or LSTM) to generate textual descriptions of
images. The goal is to apply multimodal concepts: feature extraction, feature
fusion, sequence modelling, and model evaluation.

## Requirements

1. **CNN part.** Use EfficientNetB0 or MobileNet (pretrained) to extract
   discriminative features. **Backbone parameters must be < 6M.**
2. **Sequence modelling part.** Either:
   - **Transformer** — must be built from scratch. ≤ 4 MultiHead Attention
     blocks in the encoder, ≤ 4 in the decoder. May not use PyTorch's
     Transformer classes.
   - **LSTM** — must be built from scratch. May not use `torch.nn.LSTM` or
     `torch.nn.LSTMCell`. ≤ 8 layers. An attention mechanism may be added.

   *This project chose the Transformer path.*
3. Apply **advanced data augmentation** (random flips, rotations, colour
   jittering, etc.) to improve generalisation and robustness.
4. Optimise using any optimizer of choice.
5. Aim for high validation performance on the Kaggle leaderboard.
6. Predictions on the unlabelled test images are submitted via the
   "Submit Prediction" button.
7. **Maximum 5 submissions per day.**

## Training procedure specified in the brief

- Inputs to the CNN feature extractor (VLM encoder): the images.
- Inputs to the sequence model (VLM decoder): the corresponding 5 captions,
  `captions[:, :-1]` (excluding the end token).
- Targets: the same 5 captions, `captions[:, 1:]` (excluding the start token).
- Objective: generalisation performance on the unseen test set.

## Submission format

CSV with exactly two columns:

```
Id,Caption
test_000001.jpg,A child is playing outside
test_000002.jpg,Two dogs are running on a road
test_000003.jpg,A man is standing near a building
```

`Id` = test image filename. `Caption` = predicted caption.
No extra columns. Do not change column names. Do not rename the test images.

## Evaluation

Leaderboard score = **BLEU-4**.

## Final deliverable (via Sakai)

Source code plus pre-trained parameters, zipped, with a description text file
explaining how to run the code. Codes will be run and tested, so they must be
well organised.

## Grading

Leaderboard BLEU-4 **plus** methodology, originality, explanation, and
compliance with the rules above. Academic honesty rules apply.

## Reference lectures

Lecture 8, Lecture 9, Lecture 10 (linked on the course site).

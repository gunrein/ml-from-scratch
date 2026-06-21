# Rung 4 — Bigram language model

**Goal:** Build the first *language* model: predict the next character from the current
one. Do it two ways — a count-based probability table and a tiny neural net — and show
they reach the same loss.

**Prerequisite:** Rung 3 (you can build and train a small net).

## Why this rung exists

This is where the curriculum turns toward language. A language model is just "predict the
next token given context"; the bigram (context = 1 previous character) is the smallest
honest version. It introduces the vocabulary that runs through everything after:
tokenization, one-hot inputs, **logits → softmax → probabilities**, **negative
log-likelihood** as the loss, and **sampling** to generate. Building it both as counts and
as a neural net reveals that the neural version is *learning* the same statistics.

## The math

- Tokenize at the **character level**: a map char ↔ index, plus a special start/end token.
- **Count version:** `N[i][j]` = times char `j` follows char `i`; normalize each row to a
  probability distribution `P`.
- **Loss (NLL / cross-entropy):** quality = average `-log P(actual next char)` over the
  data. Lower is better; relates to perplexity.
- **Neural version:** input one-hot char → single linear layer → **logits**;
  `softmax(logits)` → probabilities. `softmax(z)_k = exp(z_k) / Σ exp(z_j)`. Train by
  minimizing the same NLL. (Logits are log-counts; softmax exponentiates them — the two
  models are doing the same thing.)
- **Sampling:** draw the next char from the predicted distribution; feed it back; repeat.

## Your load-bearing piece (by hand)

1. Build the count matrix and normalize rows to probabilities; compute the dataset NLL.
2. Implement **sampling** from a discrete distribution.
3. For the neural version: the **forward pass** (one-hot → logits → softmax) and the
   **cross-entropy loss**, expressed via the engine so it trains.

## What I'll scaffold

- A small dataset (a names list, or a tiny text corpus) and the char↔index maps.
- Count-matrix plumbing and a heatmap visualization of the bigram counts.
- The training loop for the neural version (reusing rung 3's loop shape).
- **Numerical-stability note** I'll handle: subtract the max logit before `exp` to avoid overflow.

## How we verify

- The neural bigram's converged loss ≈ the count-based NLL (they should nearly match).
- Generated samples are recognizably bigram-quality (locally plausible, globally babble).

## Concepts to internalize

- Logits vs. probabilities; what softmax does and why.
- NLL/cross-entropy as *the* loss for classification over a vocabulary.
- Sampling vs. taking the argmax (why we sample to generate diverse text).
- Smoothing (avoiding zero probabilities / infinite loss).

## Done when

You can train the neural bigram to match the count-based loss and sample text from it,
and explain softmax + cross-entropy in your own words.

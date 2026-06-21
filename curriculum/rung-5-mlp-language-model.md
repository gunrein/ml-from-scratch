# Rung 5 — MLP language model (Bengio 2003)

**Goal:** Extend context beyond a single character and introduce **learned embeddings**:
predict the next char from the previous `k` chars via an MLP. Beat the bigram's loss.

**Prerequisite:** Rung 4 (bigram, softmax, cross-entropy, sampling).

## Why this rung exists

A bigram can't use more than one character of context, so it can't capture much structure.
This rung introduces the two ideas that carry all the way to the transformer:
**embeddings** (each token becomes a learned dense vector instead of a one-hot) and a
**context window** (condition on the last `k` tokens). It also forces the practical skills
of real training: minibatches, a train/val split, and reading loss curves to diagnose
under/overfitting.

## The math

- **Context window** of size `k` (a.k.a. block size): inputs are `k` previous chars.
- **Embedding table** `C`: shape `vocab × d`; look up each context char's row to get its
  vector. Concatenate the `k` vectors → a `k·d` input.
- **Hidden layer** with `tanh`, then an output layer → logits → softmax → cross-entropy
  (same loss as rung 4).
- **Minibatching:** average the loss/gradient over a random subset each step (faster, noisier, regularizing).
- **Train/val split:** measure generalization, not memorization.

## Your load-bearing piece (by hand)

1. The **embedding lookup + concatenation** that turns `k` context indices into the network input.
2. The **forward pass** through the hidden layer to logits, and the cross-entropy
   (reusing rung 4's softmax+NLL).
3. **Minibatch sampling** of `(context, target)` pairs.

## What I'll scaffold

- Dataset construction: slide a window of size `k` over the corpus to build `(context, target)` pairs.
- The embedding table and layer parameters + init.
- The training loop with minibatches and periodic train/val loss reporting.
- Visualizations: loss curve, and a 2D scatter of the learned embeddings (do vowels cluster?).

## Heads-up: performance

This is where the **scalar** autograd engine starts to feel slow. We'll likely introduce a
**minimal tensor/matrix type** (batched ops + autograd) here or at rung 6 — still no ML
framework, just arrays instead of one `Value` per number. See the note in the curriculum README.

## How we verify

- Validation loss is **lower than the bigram** baseline.
- Embeddings show sensible structure in the 2D plot.
- Samples are noticeably more word-like than rung 4's.

## Concepts to internalize

- Embeddings as learned, dense token representations (vs. one-hot).
- Context window / block size as a capacity-vs-cost knob.
- Train vs. val loss: the shape that signals overfitting; how learning rate and model size affect it.

## Done when

The MLP language model beats the bigram on validation loss, embeddings look structured,
and you can explain why embeddings + context help.

# Rung 8 — Small character-level GPT

**Goal:** Stack transformer blocks into a small GPT, train it on a tiny corpus
(e.g. "tiny Shakespeare"), and generate new text autoregressively.

**Prerequisite:** Rung 7 (a working transformer block).

## Why this rung exists

This is the payoff: a complete, if tiny, generative language model assembled entirely from
pieces you built and understand. Nothing here is conceptually new — it's wiring rung 7
blocks into the full GPT architecture and adding the generation loop. When it produces
Shakespeare-ish text, you'll understand *every* matrix multiply that made it happen.

## The math / architecture

Forward pass:

1. **Token embeddings** + **positional embeddings** → input vectors.
2. **N transformer blocks** (rung 7) in sequence.
3. **Final layer norm**.
4. **Linear head** → logits over the vocabulary.
5. **Cross-entropy** against the next token (training) — the rung-4 loss, unchanged.

**Autoregressive generation:** feed a context → take the last position's logits →
`softmax` → sample a token → append → repeat. Controls:
- **Temperature:** divide logits by `T` before softmax (`T<1` sharper/safer, `T>1` more random).
- **Top-k:** sample only from the `k` most probable tokens.

## Your load-bearing piece (by hand)

1. The **autoregressive generation loop** (context management, sampling, feedback).
2. Wiring the **full forward pass** (embeddings → blocks → final norm → head).
3. The **config** that defines the model (block size, embedding dim, head count, layer count).

## What I'll scaffold

- The data pipeline (load corpus, char↔index maps, batch sampler).
- The top-level training loop with periodic train/val loss + sample dumps.
- Optional checkpoint save/load and a small CLI to sample from a trained model.
- Visualizations: loss curve, and sampled text rendered to HTML.

## How we verify

- Validation loss decreases steadily and beats the rung-5 MLP language model.
- Generated text locally resembles the corpus (real words, plausible character n-grams).
- (Sanity) overfit a tiny dataset to ~zero loss first, to confirm the whole pipeline learns.

## Concepts to internalize

- How the full GPT forward pass composes everything from rungs 4–7.
- Temperature and top-k as generation-quality/diversity knobs.
- Why "scale up the same thing" (more data, params, context) is the path from this toy to a real LLM.

## Done when

The GPT trains, beats earlier baselines on validation loss, and generates text that
clearly resembles the training corpus.

## Beyond rung 8 (optional follow-ons)

- **Subword tokenization (BPE)** — Zero to Hero: "Let's build the GPT Tokenizer".
- **Reproducing GPT-2 (124M)** — Zero to Hero: "Let's reproduce GPT-2" (this is where pure
  CPU Rust hits its ceiling; a GPU/PyTorch port would be the move if you want real scale).
- **Post-training:** instruction tuning, RLHF/DPO — the steps that turn a base LM into an
  assistant. Conceptual study; out of scope for from-scratch CPU training.

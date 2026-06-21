# Rung 7 — Transformer block

**Goal:** Assemble a full transformer block: multi-head attention + a feedforward network,
wired with residual connections and layer normalization, plus positional information.

**Prerequisite:** Rung 6 (one working attention head).

## Why this rung exists

A single attention head trains but is weak and shallow. The transformer block adds the
three ingredients that make attention work *deeply* and *stably*: **multiple heads** (attend
to different things in parallel), **residual connections** (let gradients flow through deep
stacks), and **layer normalization** (keep activations well-scaled so training doesn't
explode or vanish). You'll also add **positional encoding**, because attention alone is
order-blind. After this rung, stacking into a GPT (rung 8) is just repetition.

## The math

- **Multi-head attention:** run `h` independent heads (rung 6) on slices of the dimension,
  concatenate their outputs, project back with `W_o`.
- **Residual connections:** `x = x + sublayer(x)`. The identity path is what lets gradients
  reach early layers in a deep stack.
- **Layer normalization:** normalize each token's vector to mean 0 / variance 1, then scale
  and shift with learned `γ, β`: `LN(x) = γ · (x - μ)/√(σ² + ε) + β`.
- **Feedforward (position-wise MLP):** `Linear(d → 4d) → nonlinearity → Linear(4d → d)`.
- **Positional encoding:** add a per-position vector (learned positional embeddings are
  simplest) so the model knows token order.
- Typical **pre-norm** block: `x = x + MHA(LN(x))`, then `x = x + FFN(LN(x))`.

## Your load-bearing piece (by hand)

1. **Layer normalization** — the forward pass (and understand its backward; gradient-check it).
2. The **residual wiring** (where exactly the `x +` goes).
3. The **multi-head split/merge** (slice into heads, run rung-6 attention, concatenate, project).

## What I'll scaffold

- The block struct that composes MHA + FFN + the two LayerNorms + residuals.
- Positional embeddings and config (dims, head count, etc.).
- Optional dropout.

## How we verify

- **Gradient check** on LayerNorm specifically (it's the trickiest backward).
- The block trains stably and goes deeper than rung 6 without exploding/vanishing losses.
- Ablation: removing residuals or LayerNorm visibly hurts training (good intuition builder).

## Concepts to internalize

- Why residuals enable depth (gradient highways).
- What LayerNorm normalizes (per-token, across features) and why it stabilizes training.
- Multi-head as parallel attention subspaces; the role of the FFN.
- Why position must be injected explicitly.

## Done when

A full transformer block trains stably, LayerNorm passes its gradient check, and you can
explain what each sub-component contributes.

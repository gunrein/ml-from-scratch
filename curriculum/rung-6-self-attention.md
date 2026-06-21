# Rung 6 — Self-attention

**Goal:** Build a single head of causal self-attention — the core mechanism of the
transformer — in isolation, and see it learn to route information between tokens.

**Prerequisite:** Rung 5 (embeddings, context windows, a tensor type if we built one).

## Why this rung exists

The MLP in rung 5 has a fixed-size context and treats it as one flat blob — it can't let
tokens *selectively* draw on each other. Self-attention solves exactly this: each token
builds a query, compares it against every (allowed) token's key, and uses the resulting
weights to pull a blend of their values. The weights are **data-dependent**, so the model
learns *what to attend to*. This is the single most important idea in the whole curriculum —
take your time here.

## The math

For inputs `X` (one row per token, dimension `d`):

- Project to **queries, keys, values**: `Q = X·W_q`, `K = X·W_k`, `V = X·W_v`.
- **Scores:** `S = Q·Kᵀ`, then scale: `S / √(d_k)`. (The scale keeps the softmax from
  saturating as `d_k` grows.)
- **Causal mask:** set `S[i][j] = -∞` for `j > i`, so a token can only attend to itself and
  earlier tokens (essential for next-token prediction — no peeking at the future).
- **Weights:** `A = softmax(S)` row-wise (each row sums to 1).
- **Output:** `O = A·V` — each token's output is a weighted blend of past values.

A useful intuition to build first: start from a plain *average* of past tokens (a
lower-triangular matrix of equal weights), then realize attention just makes those weights
*learned and input-dependent*.

## Your load-bearing piece (by hand)

Implement one attention head end to end: compute `Q,K,V`, the scaled scores `Q·Kᵀ/√d_k`,
apply the causal mask, row-wise softmax, and the final `A·V`. This calculation is the heart
of the project — implement it yourself.

## What I'll scaffold

- The tensor/matrix type with batched matmul + autograd, if not already built in rung 5.
- Parameter init for `W_q, W_k, W_v` and the surrounding plumbing/embeddings.
- An attention-weight **heatmap** visualization so you can literally see what each token attends to.

## How we verify

- Attention rows sum to 1 and the mask is respected (zero weight on future positions).
- **Numerical gradient check** on the head.
- A toy task where attention provably beats the rung-5 MLP (e.g. "copy the token that
  appeared after the previous occurrence of X").

## Concepts to internalize

- Query/key/value roles; why the dot product measures relevance.
- Why we scale by `√(d_k)`; why we mask for causal/autoregressive modeling.
- Attention as **learned, data-dependent averaging** over the context.

## Done when

A single attention head trains, passes the gradient check, and its heatmap shows
sensible, mask-respecting attention.

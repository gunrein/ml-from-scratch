# Rung 3 — Multi-layer perceptron (MLP)

**Goal:** Build `Neuron`, `Layer`, and `MLP` on top of the rung-2 engine, and train one
to solve a task a straight line *cannot* — a nonlinearly-separable toy classification set.

**Prerequisite:** Rung 2 (working autograd engine).

## Why this rung exists

This is the first real neural network, and the payoff for building the engine: because
every operation goes through `Value`, backprop through an arbitrarily deep network is
*automatic*. You'll see that "deep learning" is mostly composing the simple pieces you
already have (weighted sums + a nonlinearity) and letting autograd handle the rest.

## The math

- A neuron: `out = activation( Σ wᵢ·xᵢ + b )`. The nonlinearity (e.g. `tanh`) is what lets
  stacked layers represent non-linear functions — without it, any stack collapses to a
  single linear map.
- A layer: many neurons over the same inputs. An MLP: layers feeding into layers.
- Training loop: **zero grads → forward → compute loss → `backward()` → update params**.

## Your load-bearing piece (by hand)

1. The **forward pass** of a `Neuron` and a `Layer` (the weighted sum + activation),
   expressed in terms of `Value` ops so autograd tracks it.
2. The **training loop**: zeroing gradients, calling `backward()`, and applying the update
   to every parameter. (Watch for the classic bug: forgetting to zero grads between steps —
   they accumulate.)

## What I'll scaffold

- Parameter collection (`fn parameters() -> Vec<...>`) so the loop can update them all.
- Weight initialization.
- A toy dataset generator (e.g. two interleaving "moons" or concentric blobs).
- The loss function (start with MSE or a simple margin/hinge loss; cross-entropy comes in rung 4).
- Decision-boundary visualization (HTML/Plot grid colored by prediction).

## How we verify

- Loss decreases over training.
- The decision boundary plot shows the MLP separating classes a line couldn't.
- Spot-check a few gradients with the numerical gradient checker from rung 2.

## Concepts to internalize

- Why a nonlinearity is essential (without it, depth buys nothing).
- The standard training-loop shape (you'll reuse it for the rest of the curriculum).
- Parameter count vs. capacity vs. overfitting (foreshadows rung 5).

## Done when

The MLP fits a nonlinearly-separable toy dataset and you can read the decision boundary
from the plot.

# Rung 1 — Gradient descent

**Goal:** Train the *same* linear regression as `compute_model`, but iteratively by
following gradients instead of the closed-form OLS formula — and verify it converges
to the same `alpha`/`beta`.

**Prerequisite:** Rung 0 (existing `src/lib.rs`).

## Why this rung exists

OLS has an exact formula *only* because linear regression is simple. The moment a model
has a nonlinearity (rung 3+), no closed form exists. Gradient descent is the general
method: measure the error, find the direction that reduces it, take a small step, repeat.
It is the engine that trains every neural net later in this curriculum. Because we already
know the right answer here (from OLS), rung 1 lets us validate the new machinery against
known-good output.

## The math

Mean Squared Error over `n` observations, with prediction `ŷ_i = β·x_i + α` and
residual `r_i = y_i - ŷ_i`:

$$L(\beta, \alpha) = \frac{1}{n}\sum_{i=1}^{n} r_i^2$$

Update rule, with learning rate `η`:

$$\beta \leftarrow \beta - \eta \frac{\partial L}{\partial \beta}, \qquad
  \alpha \leftarrow \alpha - \eta \frac{\partial L}{\partial \alpha}$$

## Your load-bearing piece (by hand)

Derive, then implement, the two partial derivatives — apply the chain rule to
`(1/n)·Σ r_i²` with `r_i = y_i - (β·x_i + α)`. Express each as an average over the data.
Then implement the update step using `η`.

*(The clean result you're aiming for is a sum over points of the residual times the
relevant factor — derive it yourself; don't look it up.)*

## What I'll scaffold

- `src/gradient_descent.rs` — a `train(observations, learning_rate, epochs) -> LinearModel`
  with parameter init (e.g. `α=0, β=0`), the loop, and per-epoch loss recording.
- An example `examples/rung-1-gradient-descent.rs` that runs it on the ball-drop data.
- Loss-curve visualization (epochs vs. `L`) reusing the HTML/Plot approach.

## How we verify

- **Known-answer test:** trained `α`/`β` match OLS values from the existing tests within tolerance.
- The recorded loss decreases over epochs and flattens out.

## Concepts to internalize

- Learning rate: too large → diverges/oscillates; too small → crawls.
- Why feature scaling matters (raw `x` magnitudes affect gradient scale and stable `η`).
- "Convergence" = gradients near zero = bottom of the loss bowl.

## Done when

Iterative training reproduces the OLS `alpha`/`beta` (within tolerance) and you can
explain why a bad learning rate breaks it.

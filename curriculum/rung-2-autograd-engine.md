# Rung 2 — Autograd engine (micrograd-style)

**Goal:** Build a tiny reverse-mode automatic-differentiation engine over scalars: a
`Value` type that records the operations used to compute it and can run `.backward()`
to fill in every gradient via the chain rule.

**Prerequisite:** Rung 1 (you now know what a gradient *is* and how it's used).

## Why this rung exists

In rung 1 you derived gradients by hand. That doesn't scale — a transformer has millions
of parameters and a deep computational graph. Autograd does it mechanically: every
operation knows its own *local* derivative, and the chain rule composes them backward
through the graph. This single abstraction is what makes every later rung tractable —
once it works, you never hand-derive a gradient again.

## The math

Each value is a node in a computational graph. For an output `L`, every node `v` gets
`∂L/∂v`. The chain rule says a node's gradient is the sum, over its consumers, of
(consumer's gradient × local derivative of the consumer w.r.t. this node).

Local derivatives you'll need:
- `c = a + b` → `∂c/∂a = 1`, `∂c/∂b = 1`
- `c = a * b` → `∂c/∂a = b`, `∂c/∂b = a`
- `c = aⁿ`   → `∂c/∂a = n·aⁿ⁻¹`
- `c = tanh(a)` → `∂c/∂a = 1 - tanh²(a)`
- `c = exp(a)`  → `∂c/∂a = exp(a)`

Gradients **accumulate** (`+=`), because a node used in multiple places contributes
through each path.

## Your load-bearing piece (by hand)

1. For each operation, write the **backward step**: given the output's gradient, add the
   correct contribution to each input's gradient (the local-derivative rules above).
2. Implement the **backward pass driver**: topologically sort the graph from the output,
   seed the output gradient to 1.0, then visit nodes in reverse order calling each
   node's backward step.

## What I'll scaffold

- The `Value` type and its internal storage. **Rust note:** a node needs shared, mutable
  access to its children's gradients. Two idiomatic options I'll set up and we'll pick:
  (a) `Rc<RefCell<Inner>>` with closures for backward, or (b) a **tape/arena**: a `Vec`
  of nodes referenced by index (often cleaner in Rust, avoids `RefCell` borrow gymnastics).
- Operator overloading (`Add`, `Mul`, etc.) and helper constructors.
- Optional: graph visualization (render the computational graph to HTML/SVG).

## How we verify

- **Numerical gradient check:** for a small expression, compare each analytic gradient to
  a finite-difference estimate `(L(x+ε) - L(x-ε)) / 2ε`. This is the gold-standard test
  and we'll reuse it for every later rung.
- **Re-derive rung 1:** rebuild linear-regression gradient descent using the engine and
  confirm it matches the hand-derived version.

## Concepts to internalize

- Forward pass builds the graph; backward pass traverses it once.
- Why gradients accumulate and must be zeroed between steps.
- Reverse-mode is efficient when there are many inputs and one output (exactly our case: a
  scalar loss).

## Done when

The numerical gradient check passes on a non-trivial expression, and linear regression
trains using only the engine (no hand-written gradients).

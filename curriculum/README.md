# Curriculum: building up to a small LLM, from scratch, in Rust

The goal of this repo is **intuition**, not a production model. We start from the
closed-form linear regression already in [`src/lib.rs`](../src/lib.rs) and climb,
one rung at a time, to a small character-level GPT that generates text — writing
every piece by hand in **pure Rust, with no ML framework dependencies**.

## Working agreement (how each session runs)

At each rung:

1. **Concept + math** — we work through *why* the rung exists and the equations behind it.
2. **You implement the load-bearing piece by hand** — the one part where the understanding
   lives (a gradient, a backward pass, the attention calculation). I do *not* pre-write it.
3. **I scaffold everything around it** — module structure, training loop, data loading, tests, visualization.
4. **We verify together** — numerical gradient checks, known-answer tests (in the style of
   the existing `round_trip` test), and plots via the existing HTML/Observable Plot setup.
5. **We confirm understanding** before moving to the next rung.

Each rung file below is self-contained enough to open cold and continue.

## The ladder

| Rung | Topic | What it unlocks | Zero to Hero lecture |
|------|-------|-----------------|----------------------|
| 0 | Linear regression (closed form) | *Already done* — `compute_model` | — |
| [1](rung-1-gradient-descent.md) | Gradient descent | Train *anything* by following gradients | (intro / micrograd) |
| [2](rung-2-autograd-engine.md) | Autograd engine | Backprop "for free" via a computational graph | 1 — building micrograd |
| [3](rung-3-mlp.md) | Multi-layer perceptron | A real neural net on the engine | 1 — building micrograd |
| [4](rung-4-bigram-language-model.md) | Bigram language model | Predicting the next token; NLL, softmax, sampling | 2 — makemore (bigram) |
| [5](rung-5-mlp-language-model.md) | MLP language model | Context windows + learned embeddings | 3 — makemore (MLP) |
| [6](rung-6-self-attention.md) | Self-attention | The core transformer mechanism | 7 — Let's build GPT |
| [7](rung-7-transformer-block.md) | Transformer block | Multi-head attention, residuals, layer norm | 7 — Let's build GPT |
| [8](rung-8-small-gpt.md) | Small character-level GPT | A working generative model | 7 — Let's build GPT |

Reference: **Neural Networks: Zero to Hero** — https://github.com/karpathy/nn-zero-to-hero
(done in Python/PyTorch; we translate the ideas into pure Rust). Later lectures
(Backprop Ninja, the GPT Tokenizer, reproducing GPT-2) are great optional follow-ons
past rung 8.

## One architectural decision to expect (around rung 5–6)

Rungs 2–4 use a **scalar** autograd engine (one `Value` per number) — perfect for
understanding, but too slow once we need attention over many tokens. Somewhere around
rung 5–6 we'll build a **minimal tensor/matrix type** with batched operations and its
own autograd. This is still "from scratch, no ML framework" — we're just operating on
arrays instead of scalars. Each affected rung file flags where this bites.

## Conventions

- **No ML/numerics crates in `src/`.** `dev-dependencies` for testing (e.g. `float-cmp`) are fine.
- **Verify analytic gradients with finite differences** (numerical gradient checking) —
  it's both a test and a learning tool, and fits the existing known-answer test style.
- **Visualize results** — reuse the HTML/Observable Plot approach in `plot_as_html` for
  loss curves, decision boundaries, embedding scatter plots, and attention heatmaps.
- **Each rung is a module + a runnable example** (`cargo run --example rung-N-...`),
  mirroring the existing `examples/physics-ball-drop-experiment`.

## Status

- [x] Rung 0 — linear regression (closed form)
- [ ] Rung 1 — gradient descent
- [ ] Rung 2 — autograd engine
- [ ] Rung 3 — MLP
- [ ] Rung 4 — bigram language model
- [ ] Rung 5 — MLP language model
- [ ] Rung 6 — self-attention
- [ ] Rung 7 — transformer block
- [ ] Rung 8 — small GPT

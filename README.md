# ml-from-scratch

Building up machine-learning ideas from first principles in **pure Rust, with no ML
framework dependencies** — for the sake of understanding, not production. The repo starts
with a closed-form linear regression ([`src/lib.rs`](src/lib.rs)) and climbs, one rung at
a time, toward a small character-level GPT that generates text.

## Inspiration & better learning material

This curriculum is heavily inspired by Andrej Karpathy's
**[Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)** — an
excellent, spelled-out video course that builds micrograd, makemore, and a GPT from
scratch. Karpathy's lectures are in Python/PyTorch; here we translate the *ideas* into
pure Rust, which is its own forcing function for understanding (you can't lean on
`loss.backward()` when you wrote `.backward()` yourself). If you want the definitive
walkthrough of this material, watch his course — it's the better learning resource, and
each rung below maps to one of its lectures.

## The learning plan

See [`curriculum/`](curriculum/README.md) for the full plan: an 8-rung ladder from
gradient descent to a small GPT, with one self-contained file per rung. Each rung covers
the concept and math, the load-bearing piece to implement by hand, how to verify it, and a
pointer to the corresponding Zero to Hero lecture.

## Running

```sh
cargo run --example physics-ball-drop-experiment
cargo test
```

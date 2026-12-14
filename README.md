# LoRA Reproduction (original code)

[![CI](https://github.com/HarshTekwani21/lora-reproduction/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshTekwani21/lora-reproduction/actions/workflows/ci.yml) [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Paper
- **Title:** LoRA: Low-Rank Adaptation of Large Language Models
- **Authors:** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen
- **Year:** 2022 (ICLR; arXiv 2021)
- **arXiv:** https://arxiv.org/abs/2106.09685 (arXiv:2106.09685)

## Official repo (authors' code — not copied here)
- https://github.com/microsoft/LoRA

> This subproject is a 100% original educational reproduction written from
> the paper's equations. No code was copied from the official repo.

## What this reproduction covers / simplifies
- **Covers:** a from-scratch LoRA layer in NumPy only — frozen `W0`,
  trainable `A (r × in)` and `B (out × r)`, `ΔW = (α/r)·B·A`, `B` zero at
  init so `ΔW = 0` initially; hand-written gradient descent (analytic
  gradients for `A` and `B`); a rank sweep `r ∈ {1, 2, 4, 8, 16, full}`.
- **Simplifies:** a synthetic linear-regression task instead of a
  pretrained language model. The true update is built rank-2 by
  construction (`W* = W0 + U·V`), `X ~ N(0,1)` (256×20), noise σ=0.01.
  No GPU, no transformer, no real pretraining — the point is the
  parameter-vs-loss trade-off of the low-rank update itself.

## Install

Python 3.10+ and NumPy. Clone the repo and install:

```bash
pip install -r requirements.txt
```

The `tests/` suite is runnable with pytest: `python -m pytest -q`.

## Run
```bash
python main.py
python tests/test_smoke.py   # or: python -m pytest tests/test_smoke.py
```
Output: sweep table to stdout and `outputs/lora_sweep.csv`.

## Observed results (deterministic, seed 42; 800 GD steps, lr=0.08)
| rank | trainable params | init loss | final loss |
|---|---|---|---|
| 1 | 36 | 7.156718 | 2.389573 |
| 2 | 72 | 7.156718 | 0.000100 |
| 4 | 144 | 7.156718 | 0.000100 |
| 8 | 288 | 7.156718 | 0.000099 |
| 16 | 576 | 7.156718 | 0.000097 |
| full | 320 | 7.156718 | 0.000131 |

Reading: the true update is rank 2, so `r=2` (72 params) already reaches
the noise floor (σ² = 0.0001), matching full fine-tuning (320 params)
with ~4.4× fewer trainable parameters; `r=1` cannot represent the update.

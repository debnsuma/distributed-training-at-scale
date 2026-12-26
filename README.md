# Distributed Training at Scale

**Read the book: <https://debnsuma.github.io/distributed-training-at-scale/>** ([PDF](https://debnsuma.github.io/distributed-training-at-scale/Distributed-Training-at-Scale.pdf))

Distributed LLM training, from first principles. A book with code you can run: every idea is
explained with a diagram, the maths behind it, and a short script that measures it on real GPUs.

This book is a work in progress.

## What is here

| Chapter | Question it answers | Code |
|---|---|---|
| 1. Meet the machine | How fast does a GPU compute, and how fast can GPUs exchange data? | [code/01-cluster](code/01-cluster) |
| 2. The memory wall | Why does a model that fits on a GPU fail to train on it? | [code/02-memory-wall](code/02-memory-wall) |

## Quick start

You need a machine with an NVIDIA GPU, Linux, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/debnsuma/distributed-training-at-scale.git
cd distributed-training-at-scale
make setup     # uv sync: creates .venv and installs the pinned packages
make check     # prints the GPUs, memory and versions this machine has
make test      # fast checks, no GPU needed
make run       # runs every script of every chapter
make book      # rebuilds the book from the code and the results
```

Nothing is downloaded when the scripts run: the models have random weights, because memory and
speed depend on the shape of a model and not on what it has learned. Results are written to
`results/<your-gpu>/` as JSON.

## The book

The book lives in `book/` and is built from the code and the measured results, so the two cannot
drift apart. Code listings are read from the scripts with their real line numbers, and every
number and chart is read from `results/`. `make book` needs Quarto, and Chrome or Chromium for
the PDF. It writes the site and the PDF to `book/_book/`.

## Tested on

Every script is run on both machines below before it is published.

| | NVIDIA A100 server | NVIDIA DGX Spark |
|---|---|---|
| GPUs | 8 x A100-SXM4 80 GB, joined by NVLink | 1 x GB10 |
| Memory | 80 GB per GPU | 128 GB shared between CPU and GPU |
| CPU architecture | x86_64 | aarch64 |
| OS | Ubuntu 24.04 | Ubuntu 24.04 |
| Python, PyTorch | 3.12, 2.16 (CUDA 13) | 3.12, 2.16 (CUDA 13) |

On a machine with one GPU, the scripts that measure links between GPUs report that there are none.

## Companion

[Inference at Scale](https://github.com/debnsuma/inference-at-scale) covers what happens after
training: serving the model to many users.

# Distributed Training at Scale

Distributed LLM training, from first principles. A book with code you can run: every idea is
explained with a diagram, the maths behind it, and a short script that measures it on real GPUs.

This book is a work in progress.

## The book

The book lives in `book/` and is built from the code and the measured results, so the two cannot
drift apart.

```bash
make book      # needs Quarto and uv; writes the site to book/_book/
```

Open `book/_book/index.html` in a browser to read it.

Its companion, [Inference at Scale](https://github.com/debnsuma/inference-at-scale), covers what
happens after training: serving the model to many users.

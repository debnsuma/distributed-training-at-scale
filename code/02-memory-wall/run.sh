#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash code/02-memory-wall/run.sh
set -euo pipefail
CHAPTER=02-memory-wall
source code/lib.sh

run 01_bytes_per_parameter uv run python code/02-memory-wall/01_bytes_per_parameter.py
run 02_measure_step uv run python code/02-memory-wall/02_measure_step.py
run 03_activation_growth uv run python code/02-memory-wall/03_activation_growth.py

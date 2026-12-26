#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash code/01-cluster/run.sh
set -euo pipefail
CHAPTER=01-cluster
source code/lib.sh

run 01_inventory uv run python code/01-cluster/01_inventory.py
run 02_link_bandwidth uv run python code/01-cluster/02_link_bandwidth.py
run 03_compute_rate uv run python code/01-cluster/03_compute_rate.py

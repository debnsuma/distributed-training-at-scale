"""`uv run python -m dts` prints what this machine is, before any script runs."""

from dts import environment, machine_tag

for key, value in environment().items():
    print(f"{key:<14}{value}")
print(f"{'results tag':<14}{machine_tag()}")

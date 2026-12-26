# Every target runs through uv. `make setup` is the only step a fresh clone needs.
CH1 := code/01-cluster
CH2 := code/02-memory-wall

.PHONY: setup check test lint ch1 ch2 run book

setup:
	uv sync

check:
	uv run python -m dts

test:
	uv run pytest -q

lint:
	uv run ruff check .

ch1:
	uv run python -m dts.run $(CH1)/01_inventory.py
	uv run python -m dts.run $(CH1)/02_link_bandwidth.py
	uv run python -m dts.run $(CH1)/03_compute_rate.py

ch2:
	uv run python -m dts.run $(CH2)/01_bytes_per_parameter.py
	uv run python -m dts.run $(CH2)/02_measure_step.py
	uv run python -m dts.run $(CH2)/03_activation_growth.py

run: check ch1 ch2

# The book tools need two small packages and no GPU, so they run without the project install.
KIT := uv run --no-project --with pygments --with pyyaml --with pypdf python -m

book:
	$(KIT) bookkit.build
	cd book && quarto render
	$(KIT) bookkit.site book/_book
	$(KIT) bookkit.pdf book

# Every target runs through uv. `make setup` is the only step a fresh clone needs.
.PHONY: setup test lint book

setup:
	uv sync

test:
	uv run pytest -q

lint:
	uv run ruff check .

# The book tools need two small packages and no GPU, so they run without the project install.
KIT := uv run --no-project --with pygments --with pyyaml python -m

book:
	$(KIT) bookkit.build
	cd book && quarto render
	$(KIT) bookkit.site book/_book

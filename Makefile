install-w-venv:
	uv run --with  -- python -c "import qg"

install:
	uv run --no-project -- python -c "import qg"

test:
	python3 -m pytest
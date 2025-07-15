install-w-venv:
	uv run delay-neural-operator

install:
	uv pip install -e .

test:
	python3 -m pytest
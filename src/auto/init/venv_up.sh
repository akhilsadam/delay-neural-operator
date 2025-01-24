{ # try
	source .venv/bin/activate
} || { # catch
    python3 --version
    pip --version
  	pip install uv
	uv venv
	source .venv/bin/activate
}
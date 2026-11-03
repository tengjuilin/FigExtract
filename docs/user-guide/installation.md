# Installation

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tengjuilin/FigExtract.git
cd FigExtract
uv sync
```

`uv venv` alone creates an empty environment; always run `uv sync` (or any `uv run ...`, which syncs first).

## API key

Models are called through OpenRouter. Copy the template and set `OPENROUTER_API_KEY`:

```bash
cp .env.example .env
```

`.env` is gitignored. Never commit or print the key.

## Check the installation

The test suite includes an end-to-end run with a mock model and calls no API:

```bash
uv run pytest
```

## Jupyter kernel

The notebooks use the kernel `figextract` ("figextract (uv)"). Register it once, and again after recreating the virtual environment:

```bash
uv run python -m ipykernel install --user --name figextract --display-name "figextract (uv)"
```

If `import figextract` fails inside the kernel, macOS may have hidden the editable `.pth` file. Reinstall the package:

```bash
uv sync --reinstall-package figextract
```

## Building these docs

```bash
uv run --group docs sphinx-build -b html docs docs/_build/html
```

Open `docs/_build/html/index.html`. For live reload, add `sphinx-autobuild` to the `docs` group and run `sphinx-autobuild docs docs/_build/html`.

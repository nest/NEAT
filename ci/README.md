# Running NEAT's CI locally

Every test configuration of NEAT's CI is defined once, in `ci/matrix.toml`, and
run by `ci/run.py`, both on GitHub Actions (`.github/workflows/tests.yml`) and
on your machine. A configuration that passes locally therefore passes on CI.

Requirements: Docker and Python >= 3.11 (the script uses only the standard
library).

```bash
python ci/run.py --list              # show the configurations
python ci/run.py py3.12 nest3.10     # build the images if needed, then run
python ci/run.py all                 # run every configuration
```

Each configuration gets an image `neat-ci:<name>` with its Python version,
simulators and NEAT's dependencies (`ci/Dockerfile`). NEAT itself is installed
in a fresh container on every run, from the files git tracks in your working
tree, uncommitted changes included. Untracked files are left out, as they
would be on CI: `git add` a new file to include it. The repository is never
mounted into the container, so a run cannot change it.

## Offline

Build the images while online; afterwards, runs need no network:

```bash
python ci/run.py all --build-only
python ci/run.py all --offline
```

`--offline` runs the containers with `--network=none`, so it also catches tests
that would download something. Rebuild the images (without `--offline`) after
changing `ci/Dockerfile`, `ci/matrix.toml` or the dependencies in
`pyproject.toml`.

## Distributions

The `dist` configuration builds the sdist and, from it, a wheel, checks both
with `twine`, and runs the wheel tests of `[tool.cibuildwheel]` on the installed
wheel. It works offline. To build the manylinux wheels exactly as the release
workflow (`.github/workflows/publish.yml`) does, run cibuildwheel, which reads
its settings from `pyproject.toml` (this needs network):

```bash
pipx run cibuildwheel --platform linux
```

## Adding a configuration

Add a `[config.<name>]` table to `ci/matrix.toml`; the keys are documented at
the top of that file. GitHub Actions picks it up automatically. Mark
configurations that may fail, such as release candidates, with
`experimental = true`.

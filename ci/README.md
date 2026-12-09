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

## Dependency updates

Every Monday, the canary workflow (`.github/workflows/canary.yml`) checks for
upstream changes that could break NEAT:

- It runs every configuration with `--latest`, which rebuilds the image without
  cache and lets pip install pre-releases, so unpinned dependencies (NumPy,
  NEURON, NESTML, Brian2, ...) are tested at their newest release. These images
  are tagged `neat-ci:<config>-latest` and leave the regular ones untouched.
- `ci/check_updates.py` compares what `ci/matrix.toml` pins with upstream: NEST
  tags, `==` pins on PyPI, and supported Python versions.

The results go to one issue titled "Dependency update report", which is
updated weekly and closed once there is nothing left to report. Updates that
stay within a tested release series (a newer NEST tag of the same major.minor
version, the newest release of a pinned package with the same major version)
are written to `ci/matrix.toml` by `ci/check_updates.py --apply` and proposed
in a pull request from the branch `ci/dependency-updates`; configuration names
that contain the version, such as `nest3.11rc4`, are renamed with it. New
release series (a new NEST minor version, a new major version of a package, a
new Python) are only reported, as they need new configurations.

The pull request needs "Allow GitHub Actions to create and approve pull
requests" enabled under Settings → Actions → General. Pull requests opened with
the workflow's default token do not trigger other workflows, so the tests do
not run on it by themselves. Either start "NEAT tests" by hand on the branch
`ci/dependency-updates`, or store a fine-grained token with contents and
pull-requests write access to the repository as the secret `CI_UPDATE_TOKEN`. Dependabot
(`.github/dependabot.yml`) keeps the GitHub Actions versions up to date. To run
the checks locally:

```bash
python ci/check_updates.py
python ci/run.py py3.13 --latest
```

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

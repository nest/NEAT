# -*- coding: utf-8 -*-
#
# run.py
#
# This file is part of NEST.
#
# Copyright (C) 2004 The NEST Initiative
#
# NEST is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# NEST is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST.  If not, see <http://www.gnu.org/licenses/>.

"""
Run NEAT's CI configurations in Docker, locally and on GitHub Actions.

The configurations are defined in ci/matrix.toml. For each one, an image with
its Python version, simulators and dependencies is built from ci/Dockerfile.
NEAT is then installed in a fresh container from the files git tracks in the
working tree (including uncommitted changes and staged new files), and the
configuration's commands are run.

Usage (requires Python >= 3.11 and Docker)::

    python ci/run.py --list              # list the configurations
    python ci/run.py py3.12 nest3.10     # build images if needed, then run
    python ci/run.py all                 # run every configuration
    python ci/run.py all --build-only    # build images while online ...
    python ci/run.py all --offline       # ... and run later without network
    python ci/run.py all --latest        # test the newest dependency releases

With the environment variable ``NEAT_CI_BUILDX_CACHE=gha``, images are built
with ``docker buildx`` and cached in the GitHub Actions cache.
"""

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
CI_DIR = REPO_DIR / "ci"
IMAGE_REPOSITORY = "neat-ci"


def load_configs():
    """
    Read the CI configurations from ci/matrix.toml and fill in defaults.

    Returns
    -------
    dict
        Configuration name mapped to its settings
    """
    with open(CI_DIR / "matrix.toml", "rb") as f:
        configs = tomllib.load(f)["config"]

    for config in configs.values():
        config.setdefault("extras", [])
        config.setdefault("pip", [])
        config.setdefault("nest", "")
        config.setdefault("install_neat", True)
        config.setdefault("experimental", False)
    return configs


def get_pip_requirements(config):
    """
    Collect NEAT's dependencies from pyproject.toml, those of the requested
    optional dependency groups, and the configuration's extra requirements.

    Parameters
    ----------
    config: dict
        Settings of the configuration

    Returns
    -------
    list of str
        One pip requirement per element
    """
    with open(REPO_DIR / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)["project"]

    requirements = list(project["dependencies"])
    for extra in config["extras"]:
        requirements.extend(project["optional-dependencies"][extra])
    requirements.extend(config["pip"])
    return requirements


def image_exists(tag):
    """
    Check whether a Docker image with the given tag exists locally.

    Parameters
    ----------
    tag: str
        Image tag, e.g. ``neat-ci:py3.12``

    Returns
    -------
    bool
        Whether the image exists
    """
    result = subprocess.run(
        ["docker", "image", "inspect", tag], capture_output=True, check=False
    )
    return result.returncode == 0


def get_image_tag(name, latest):
    """
    Tag of the image of one configuration.

    Parameters
    ----------
    name: str
        Name of the configuration
    latest: bool
        Whether the image holds the newest dependency releases, see
        :func:`build_image`. These get their own tag, so that they never
        replace the images of regular and offline runs.

    Returns
    -------
    str
        The image tag
    """
    suffix = "-latest" if latest else ""
    return f"{IMAGE_REPOSITORY}:{name}{suffix}"


def build_image(name, config, latest=False):
    """
    Build the image of one configuration.

    Only ci/Dockerfile is sent to Docker as build context, as the image does
    not contain any repository files.

    Parameters
    ----------
    name: str
        Name of the configuration
    config: dict
        Settings of the configuration
    latest: bool
        Build without the Docker build cache and let pip install
        pre-releases, so that the image holds the newest releases of all
        requirements that are not pinned. Defaults to False

    Returns
    -------
    bool
        Whether the build succeeded
    """
    build_args = {
        "PYTHON_VERSION": config["python"],
        "NEST_REF": config["nest"],
        "PIP_REQUIREMENTS": "\n".join(get_pip_requirements(config)),
        "PIP_PRE": "1" if latest else "",
    }

    if latest:
        cmd = ["docker", "build", "--pull", "--no-cache"]
    elif os.environ.get("NEAT_CI_BUILDX_CACHE") == "gha":
        # cache errors must not fail the build, e.g. when the cache is full
        cmd = [
            "docker",
            "buildx",
            "build",
            "--load",
            f"--cache-from=type=gha,scope={name}",
            f"--cache-to=type=gha,mode=max,scope={name},ignore-error=true",
        ]
    else:
        cmd = ["docker", "build"]
    cmd += ["--tag", get_image_tag(name, latest)]
    for key, value in build_args.items():
        cmd += ["--build-arg", f"{key}={value}"]

    with tempfile.TemporaryDirectory() as context_dir:
        context_dir = Path(context_dir)
        (context_dir / "Dockerfile").write_bytes((CI_DIR / "Dockerfile").read_bytes())
        result = subprocess.run(cmd + [str(context_dir)], check=False)
    return result.returncode == 0


def make_source_archive():
    """
    Pack the files git tracks, as they are in the working tree, into a tar
    archive. Untracked files are left out, so a run sees what CI would see
    once the changes are committed.

    Returns
    -------
    bytes
        The tar archive
    """
    file_list = subprocess.run(
        ["git", "ls-files", "-z", "--cached"],
        cwd=REPO_DIR,
        capture_output=True,
        check=True,
    ).stdout.split(b"\0")

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for file_name in file_list:
            path = REPO_DIR / file_name.decode()
            # tracked files deleted in the working tree are skipped
            if file_name and path.is_file():
                archive.add(path, arcname=file_name.decode())
    return buffer.getvalue()


def run_config(name, config, source_archive, offline, latest=False):
    """
    Run the commands of one configuration in a fresh container.

    Parameters
    ----------
    name: str
        Name of the configuration
    config: dict
        Settings of the configuration
    source_archive: bytes
        Tar archive of the repository files, see :func:`make_source_archive`
    offline: bool
        Whether to run the container without network access
    latest: bool
        Whether to run in the image with the newest dependency releases, see
        :func:`build_image`. Defaults to False

    Returns
    -------
    bool
        Whether all commands succeeded
    """
    # the archive arrives on stdin, so the repository is never mounted and
    # nothing in it can be modified by the run
    script = ["tar -x -C /work", "cd /work"]
    if config["install_neat"]:
        script.append("pip install --no-deps --no-build-isolation .")
    script.extend(config["commands"])

    cmd = ["docker", "run", "--rm", "-i", "--shm-size=2g"]
    if offline:
        cmd.append("--network=none")
    cmd += [
        get_image_tag(name, latest),
        "bash",
        "-euxo",
        "pipefail",
        "-c",
        "\n".join(script),
    ]
    result = subprocess.run(cmd, input=source_archive, check=False)
    return result.returncode == 0


def main():
    """
    Parse the command line and build, run or list the configurations.

    Returns
    -------
    int
        Exit code: 1 if any non-experimental configuration failed, else 0
    """
    configs = load_configs()

    parser = argparse.ArgumentParser(
        description="Run NEAT's CI configurations (ci/matrix.toml) in Docker."
    )
    parser.add_argument(
        "names",
        nargs="*",
        metavar="config",
        help="configurations to run, or 'all'",
    )
    parser.add_argument(
        "--list", action="store_true", help="list the configurations and exit"
    )
    parser.add_argument(
        "--list-json",
        action="store_true",
        help="print the configurations as a JSON matrix for GitHub Actions",
    )
    parser.add_argument(
        "--build-only", action="store_true", help="build the images, run nothing"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="do not build images and run without network; "
        "the images must have been built before",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="rebuild the images without cache and with pip pre-releases, "
        "to test the newest releases of the dependencies",
    )
    args = parser.parse_args()

    if args.list_json:
        print(
            json.dumps(
                [
                    {"name": name, "experimental": config["experimental"]}
                    for name, config in configs.items()
                ]
            )
        )
        return 0
    if args.list or not args.names:
        for name, config in configs.items():
            nest = f", NEST {config['nest']}" if config["nest"] else ""
            flag = " (experimental)" if config["experimental"] else ""
            print(f"{name:<16} Python {config['python']}{nest}{flag}")
        return 0

    names = list(configs) if args.names == ["all"] else args.names
    unknown = [name for name in names if name not in configs]
    if unknown:
        parser.error(
            f"unknown configuration(s) {', '.join(unknown)}; "
            f"choose from {', '.join(configs)} or 'all'"
        )
    if args.offline and args.build_only:
        parser.error("--offline and --build-only exclude each other")
    if args.offline and args.latest:
        parser.error("--offline and --latest exclude each other")

    source_archive = None if args.build_only else make_source_archive()
    results = {}
    for name in names:
        config = configs[name]
        start = time.time()
        print(f"\n===== {name} =====", flush=True)

        tag = get_image_tag(name, args.latest)
        if args.offline:
            if not image_exists(tag):
                print(f"image {tag} missing: build it first without --offline")
                results[name] = "missing image"
                continue
        elif not build_image(name, config, args.latest):
            results[name] = "build failed"
            continue

        if args.build_only:
            results[name] = "built"
        elif run_config(name, config, source_archive, args.offline, args.latest):
            results[name] = "passed"
        else:
            results[name] = "FAILED"
        results[name] += f" ({time.time() - start:.0f} s)"

    print("\n===== summary =====")
    for name, result in results.items():
        flag = " (experimental)" if configs[name]["experimental"] else ""
        print(f"{name:<16} {result}{flag}")

    failed = [
        name
        for name, result in results.items()
        if not result.startswith(("passed", "built"))
        and not configs[name]["experimental"]
    ]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

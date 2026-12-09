# -*- coding: utf-8 -*-
#
# Dockerfile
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

# Image for one CI configuration of ci/matrix.toml; built by ci/run.py, which
# passes the configuration's settings as build arguments. NEAT itself is not
# part of the image: ci/run.py installs it from the working tree on each run,
# so code changes never require a rebuild and runs work without network.

ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

# compilers and libraries for NEST, NESTML extension modules, NEURON mechanisms
# (nrnivmodl) and CoreNEURON
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        pkg-config \
        flex \
        bison \
        libltdl-dev \
        libgsl-dev \
        libncurses-dev \
        libreadline-dev \
        libboost-dev \
        libopenmpi-dev \
        openmpi-bin \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

# build requirements of NEAT, so that it installs with --no-build-isolation
# (no network needed), plus the tools to build and check distributions
RUN pip install setuptools wheel cython numpy pytest build twine

# NEST is built from source: the nest-config shipped in the PyPI wheels points
# to the directory the wheel was built in, so NESTML cannot compile extension
# modules against them. An empty NEST_REF skips NEST.
ARG NEST_REF=
RUN if [ -n "${NEST_REF}" ]; then \
        git clone --depth 1 --branch "${NEST_REF}" https://github.com/nest/nest-simulator.git /tmp/nest-src \
        && cmake -S /tmp/nest-src -B /tmp/nest-build -DCMAKE_INSTALL_PREFIX=/opt/nest \
        && cmake --build /tmp/nest-build -j "$(nproc)" \
        && cmake --install /tmp/nest-build \
        && rm -rf /tmp/nest-src /tmp/nest-build ; \
    fi

# NEST >= 3.10 no longer installs nest_vars.sh, which used to set these
ARG PYTHON_VERSION
ENV PATH=/opt/nest/bin:${PATH} \
    PYTHONPATH=/opt/nest/lib/python${PYTHON_VERSION}/site-packages

# NEAT's dependencies and the configuration's extra packages, one per line. A
# non-empty PIP_PRE lets pip install pre-releases (ci/run.py --latest).
ARG PIP_REQUIREMENTS=
ARG PIP_PRE=
RUN printf '%s\n' "${PIP_REQUIREMENTS}" > /tmp/requirements.txt \
    && pip install ${PIP_PRE:+--pre} -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

WORKDIR /work

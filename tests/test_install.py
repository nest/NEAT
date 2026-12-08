# -*- coding: utf-8 -*-
#
# test_install.py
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

import os
import shutil
import subprocess
import uuid

import pytest

import neat

BROKEN_MOD = """
NEURON {
    SUFFIX broken_mech
    RANGE g
}

PARAMETER {
    g = 0.001 (S/cm2
}
"""


@pytest.mark.skipif(shutil.which("nrnivmodl") is None, reason="nrnivmodl not found")
def test_neatmodels_install_exits_on_failed_neuron_compilation(tmp_path):
    channel_path = tmp_path / "channels"
    channel_path.mkdir()
    mod_path = tmp_path / "mechs"
    mod_path.mkdir()
    (mod_path / "broken_mech.mod").write_text(BROKEN_MOD)

    model_name = f"broken_test_{uuid.uuid4().hex}"
    path_for_neuron_compilation = os.path.join(
        neat.__path__[0], "simulations/neuron/tmp/", model_name
    )

    try:
        result = subprocess.run(
            [
                "neatmodels",
                "install",
                model_name,
                "-s",
                "neuron",
                "-p",
                str(channel_path),
                "--neuronresource",
                str(mod_path),
            ],
            capture_output=True,
            text=True,
        )

        assert result.returncode == 1
        assert "compiling the NEURON mechanisms" in result.stderr
        assert model_name in result.stderr
        assert not os.path.exists(
            os.path.join(path_for_neuron_compilation, "build_info.json")
        )
    finally:
        shutil.rmtree(path_for_neuron_compilation, ignore_errors=True)


@pytest.mark.xfail(
    reason="NESTML <= 9.0.1: generate_nest_compartmental_target returns None "
    "instead of the error flag of generate_target"
)
def test_neatmodels_install_exits_on_failed_nest_compilation(tmp_path):
    pytest.importorskip("pynestml")

    channel_path = tmp_path / "channels"
    channel_path.mkdir()
    default_syns_path = os.path.join(
        neat.__path__[0], "simulations/nest/default_syns.nestml"
    )
    with open(default_syns_path, "r") as file:
        nestml_str = file.read()
    # referencing an undefined variable makes the model fail NESTML validation
    broken_syns_path = tmp_path / "broken_syns.nestml"
    broken_syns_path.write_text(
        nestml_str.replace("(e_AMPA - v_comp)", "(e_undefined - v_comp)")
    )

    model_name = f"broken_test_{uuid.uuid4().hex}"
    path_for_nestml_compilation = os.path.join(
        neat.__path__[0], "simulations/nest/tmp/", model_name
    )

    try:
        result = subprocess.run(
            [
                "neatmodels",
                "install",
                model_name,
                "-s",
                "nest",
                "-p",
                str(channel_path),
                "--nestresource",
                str(broken_syns_path),
            ],
            capture_output=True,
            text=True,
        )

        assert result.returncode == 1
        assert "generating or building the NEST module" in result.stderr
        assert model_name in result.stderr
    finally:
        shutil.rmtree(path_for_nestml_compilation, ignore_errors=True)

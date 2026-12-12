# -*- coding: utf-8 -*-
#
# channel_installer.py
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

try:
    import nest

    try:
        # NEST < 3.10
        from nest.lib.hl_api_exceptions import NESTErrors
    except ImportError:
        NESTErrors = nest.NESTErrors
except ImportError as e:
    pass

import os
import subprocess

import pytest
from find_libpython import find_libpython

from neat import load_neuron_model, load_nest_model, NeuronMechanismLoadError
from neat import load_arbor_model, ArborMechanismLoadError

# `nrnivmodl` needs a shared libpython to compile NEURON mechanisms, and finds it
# through `NMODL_PYLIB` or `find_libpython()`. The statically linked Pythons in
# the manylinux images that cibuildwheel tests wheels in have none.
requires_nrnivmodl = pytest.mark.skipif(
    "NMODL_PYLIB" not in os.environ and find_libpython() is None,
    reason="no shared libpython, so nrnivmodl cannot compile NEURON mechanisms",
)


def load_or_install_neuron_test_channels():
    """
    neatmodels install multichannel_test -s neuron -p channelcollection_for_tests.py
    """
    channel_file = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "channelcollection_for_tests.py")
    )
    print("check running load_or_install_neuron_test_channels")
    try:
        # load_neuron_model() calls will raise a RuntimeError is a compiled model
        # is loaded multiple times
        try:
            # raises FileNotFoundError if not compiled
            load_neuron_model("multichannel_test")
            print("loaded multichannel_test neuron model")
        except (FileNotFoundError, OSError, NeuronMechanismLoadError):
            subprocess.call(
                [
                    "neatmodels",
                    "install",
                    "multichannel_test",
                    "-s",
                    "neuron",
                    "-p",
                    channel_file,
                ]
            )
            load_neuron_model("multichannel_test")
    except RuntimeError as e:
        # h.nrn_load_dll raises RuntimeError when a mechanism library is loaded twice
        if "already loaded" in str(e).lower():
            pass
        else:
            raise


def load_or_install_arbor_test_channels():
    """
    neatmodels install multichannel_test -s arbor -p channelcollection_for_tests.py
    """
    channel_file = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "channelcollection_for_tests.py")
    )
    try:
        # raises FileNotFoundError if not compiled
        load_arbor_model("multichannel_test")
    except (FileNotFoundError, ArborMechanismLoadError):
        subprocess.call(
            [
                "neatmodels",
                "install",
                "multichannel_test",
                "-s",
                "arbor",
                "-p",
                channel_file,
            ]
        )
        load_arbor_model("multichannel_test")


def load_or_install_nest_test_channels():
    """
    neatmodels install multichannel_test -s nest -p channelcollection_for_tests.py
    """
    channel_file = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "channelcollection_for_tests.py")
    )
    try:
        # raises FileNotFoundError if not compiled
        load_nest_model("multichannel_test")
    except (NESTErrors.DynamicModuleManagementError, FileNotFoundError):
        subprocess.call(
            [
                "neatmodels",
                "install",
                "multichannel_test",
                "-s",
                "nest",
                "-p",
                channel_file,
            ]
        )
        load_nest_model("multichannel_test")

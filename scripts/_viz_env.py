"""Prepare the display settings for the MuJoCo window; import before ``mujoco``.

The passive viewer can close itself after a few seconds under Wayland, so when
``--viz``, ``--viewer`` or ``--watch`` is on the command line, this selects GLFW's x11 variant.
"""

import os
import sys

if {"--viz", "--viewer", "--watch"} & set(sys.argv):
    os.environ["PYGLFW_LIBRARY_VARIANT"] = "x11"
    os.environ.pop("WAYLAND_DISPLAY", None)

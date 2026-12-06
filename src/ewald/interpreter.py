"""Which program runs Python code in a child process: ``sys.executable``, except in the
standalone app.

A frozen app (PyInstaller: ``ewald-gui.exe``, ``EWALD.app``) has no Python at ``sys.executable``:
it is the app itself, and ``ewald-gui.exe -c CODE`` would open another window. The app ships the
console launcher ``ewald.exe`` (``ewald`` on macOS) next to it, which answers python's command
lines (``-I``, ``-m MODULE``, ``-c CODE``, ``SCRIPT.py``; packaging/windows/launch_cli.py). Every
child Python (the Forge's test run, plugin pip installs, notebook kernels, the OpenGL probe)
starts through :func:`python_executable`, so it works the same in a pip install and in the app.
"""
from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    """Whether this is the standalone app (PyInstaller sets ``sys.frozen``)."""
    return bool(getattr(sys, "frozen", False))


def python_executable() -> str:
    """The program to start for ``python -I/-m/-c/SCRIPT`` command lines: ``sys.executable``,
    or in the standalone app its console launcher next to it (``ewald.exe``), which takes them
    like python, also when the windowed ``ewald-gui.exe`` runs. Falls back to ``sys.executable``
    when the launcher is missing (an app built without it)."""
    return app_launcher() if is_frozen() else sys.executable


def app_launcher() -> str:
    """The standalone app's console launcher next to ``sys.executable`` (``ewald.exe``), which
    takes ``-m``, ``-c`` and script paths like ``python``; ``sys.executable`` when there is none."""
    exe = Path(sys.executable)
    cli = exe.with_name("ewald" + exe.suffix)
    return str(cli) if cli.is_file() else sys.executable

"""Run a notebook's cells in another Python: a Jupyter kernel per notebook.

A conda environment with a package ewald's GUI cannot import (a different torch, a DFT code's
Python bindings) still works as a notebook tab: its cells run in a kernel started from that
environment's Python, through ``jupyter_client``. The kernel needs ``ipykernel`` and ewald
(without the GUI extras). :mod:`ewald.kernel_bridge` runs the cells there with the usual notebook
rules, and the GUI's pipeline is a :class:`KernelPipeline` whose frames come from the kernel, so
the viewport, plots and local display steps work as usual::

    from ewald.kernel import Kernel
    nb.set_kernel(Kernel(python="/opt/conda/envs/ml/bin/python"))
    nb.run_all()
    nb.pipeline.compute(0)          # computed in the kernel, sent back as arrays

``Kernel.available()`` lists the Jupyter kernels installed on this computer.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading

from .interpreter import python_executable

STARTUP_TIMEOUT = 60.0


class KernelError(RuntimeError):
    """The kernel could not start, died, or the bridge failed (not an error in a cell)."""


def available() -> list[dict]:
    """Installed Jupyter kernels: ``{"name", "display_name", "python"}`` for each Python one."""
    from jupyter_client.kernelspec import KernelSpecManager

    out = []
    for name, info in sorted(KernelSpecManager().get_all_specs().items()):
        spec = info.get("spec", {})
        if spec.get("language", "").lower() != "python":
            continue
        argv = spec.get("argv") or []
        out.append({"name": name, "display_name": spec.get("display_name", name),
                    "python": argv[0] if argv else ""})
    return out


class Kernel:
    """One kernel process: ``python`` (an interpreter path) or ``name`` (an installed kernelspec)."""

    def __init__(self, python: str | None = None, name: str | None = None, display_name: str | None = None):
        if not python and not name:
            python = python_executable()   # in the standalone app its console launcher (ewald.exe)
        self.python, self.name = python, name
        self.display_name = display_name or (name if name else _short(python))
        self._km = self._kc = None
        self._lock = threading.RLock()  # the GUI computes frames on a worker thread too
        self._closing = False           # shutdown() is waiting: a start in progress gives up
        self._dir = None
        self.steps: dict = {}  # id -> results of each step at the last frame computed (status, time, output)

    def __repr__(self):
        return f"<Kernel {self.display_name!r}{' running' if self.alive else ''}>"

    @property
    def spec(self) -> dict:
        """What a notebook file keeps to start the same kernel again."""
        return {"name": self.name, "python": self.python, "display_name": self.display_name}

    @classmethod
    def from_spec(cls, spec: dict) -> Kernel:
        return cls(python=spec.get("python"), name=spec.get("name"), display_name=spec.get("display_name"))

    # ------------------------------------------------------------ process
    @property
    def alive(self) -> bool:
        return self._km is not None and self._km.is_alive()

    def start(self):
        from jupyter_client.manager import KernelManager

        with self._lock:
            if self.alive:
                return
            if self._km is not None:   # it died (crashed, or killed): forget it and its folder first
                self._forget()
            if self.name:
                km = KernelManager(kernel_name=self.name)
            else:
                km = KernelManager(kernel_name="ewald-python", kernel_spec_manager=_Specs(self.python))
            try:
                km.start_kernel(stderr=subprocess.DEVNULL)
                kc = km.blocking_client()
                kc.start_channels()
                kc.wait_for_ready(timeout=STARTUP_TIMEOUT)
                if self._closing:   # the tab closed while it started: never leave the process behind
                    raise KernelError(f"{self.display_name} was stopped while it started")
            except Exception as exc:
                try:
                    km.shutdown_kernel(now=True)
                except Exception:  # noqa: BLE001
                    pass
                raise KernelError(f"could not start {self.display_name}: {exc}") from exc
            self._km, self._kc = km, kc
            self._dir = tempfile.mkdtemp(prefix="ewald-kernel-")
            try:
                self._call("import ewald.kernel_bridge as _ewald_bridge",
                           hint=f"{self.display_name} has no ewald: run `{self.python or 'python'} -m pip install "
                                "ewald` in that environment (the GUI extras are not needed)")
            except BaseException:
                # a kernel without the bridge is not started: the next run starts it again and
                # gives the same hint, instead of "name '_ewald_bridge' is not defined"
                self.shutdown()
                raise

    def restart(self):
        with self._lock:
            if self.alive:
                self._kc.stop_channels()
                self._km.restart_kernel(now=True)
                self._kc = self._km.blocking_client()
                self._kc.start_channels()
                self._kc.wait_for_ready(timeout=STARTUP_TIMEOUT)
                self._call("import ewald.kernel_bridge as _ewald_bridge")
            else:
                self.start()

    def interrupt(self):
        if self.alive:
            self._km.interrupt_kernel()

    def shutdown(self):
        """Stop the kernel, also while a cell runs (that request then fails with KernelError)."""
        self._closing = True
        km = self._km
        if km is not None:  # without the lock: a running request holds it until the kernel is gone
            try:
                km.shutdown_kernel(now=True)
            except Exception:  # noqa: BLE001 - already gone
                pass
        with self._lock:
            if self._km is not None and self._km is not km:   # started meanwhile
                try:
                    self._km.shutdown_kernel(now=True)
                except Exception:  # noqa: BLE001
                    pass
            self._forget()
            self._closing = False

    def _forget(self):
        """Drop the client, the manager and the kernel's folder (under the lock)."""
        if self._kc is not None:
            try:
                self._kc.stop_channels()
            except Exception:  # noqa: BLE001 - its kernel is gone already
                pass
        self._km = self._kc = None
        if self._dir:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    # ------------------------------------------------------------ requests
    def _call(self, code: str, timeout: float | None = None, hint: str | None = None, on_line=None) -> str:
        """Run bridge code; returns what it printed. A Python error there raises KernelError.
        ``on_line(line)`` sees each printed line as it arrives and returns True for a line it
        took (left out of the result)."""
        with self._lock:
            if not self.alive:
                raise KernelError(f"{self.display_name} is not running")
            kc = self._kc
            msg_id = kc.execute(code, silent=False, store_history=False, allow_stdin=False)
            printed, error = [], None
            waited = 0.0
            while True:
                try:
                    msg = kc.get_iopub_msg(timeout=1.0)
                except Exception as exc:  # queue.Empty: still busy, or gone
                    waited += 1.0
                    km = self._km
                    if km is None or not km.is_alive():
                        raise KernelError(f"{self.display_name} stopped") from exc
                    if timeout is not None and waited >= timeout:
                        raise KernelError(f"{self.display_name} did not answer") from exc
                    continue
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                kind, content = msg["msg_type"], msg["content"]
                if kind == "stream" and on_line is not None:
                    partial = (printed.pop() if printed and not printed[-1].endswith("\n") else "") + \
                        content.get("text", "")
                    lines = partial.split("\n")   # not splitlines: it also splits at the mark's \x1e
                    for k, line in enumerate(lines):
                        last = k == len(lines) - 1
                        if last and not line:
                            continue
                        if last or not on_line(line.rstrip("\r")):
                            printed.append(line if last else line + "\n")
                elif kind == "stream":
                    printed.append(content.get("text", ""))
                elif kind == "error":
                    error = f"{content.get('ename')}: {content.get('evalue')}"
                elif kind == "status" and content.get("execution_state") == "idle":
                    break
            if error:
                raise KernelError(hint or f"{self.display_name}: {error}")
            return "".join(printed)

    def run(self, cells: list, index: int, run_below: bool = True, counter: int = 0, pipeline_name: str = "pipe",
            path: str | None = None, data_dirs=(), plot_style=("publication", None), on_cell=None) -> dict:
        """Run cell ``index`` of ``cells`` (``[{id, kind, source}]``) in the kernel; the bridge's result.
        ``plot_style`` is the notebook's ``(style, tokens, user rcParams)`` for the cells' own matplotlib plots.
        ``on_cell(id, running)`` is called as each cell starts and ends there (the cells below
        run again when this one makes a new ``pipe``)."""
        self.start()
        folder = self._dir
        if folder is None:   # shut down from the GUI thread right after it started
            raise KernelError(f"{self.display_name} is not running")
        out = os.path.join(folder, "result.json")
        args = [cells, index, bool(run_below), int(counter), out, pipeline_name, path, list(data_dirs),
                list(plot_style)]
        # not under the lock for the whole cell: shutdown() (closing the tab) must get it at once
        self._call(f"_ewald_bridge.run(*__import__('json').loads({json.dumps(json.dumps(args))}))",
                   on_line=None if on_cell is None else lambda line: _cell_mark(line, on_cell))
        with open(out, encoding="utf-8") as f:
            return json.load(f)

    def reset(self):
        """A fresh namespace, like restarting the kernel (it is restarted)."""
        if self.alive:
            self.restart()

    def frame(self, pipeline_name: str, frame: int):
        """Frame ``frame`` of the kernel's pipeline, computed there and read back here."""
        from .kernel_bridge import load_frame

        import numpy as np

        with self._lock:
            path = os.path.join(self._dir or tempfile.gettempdir(), f"frame-{frame}.npz")
            self._call(f"_ewald_bridge.frame({pipeline_name}, {int(frame)}, {path!r})")
            try:
                with np.load(path, allow_pickle=False) as z:
                    if "steps" in z.files:
                        self.steps = {s["id"]: s for s in json.loads(str(z["steps"]))}
                return load_frame(path)
            finally:
                os.remove(path)

    def set_enabled(self, pipeline_name: str, step_id: int, on: bool):
        """Switch a step of the kernel's pipeline on or off (the GUI's step checkbox)."""
        self._call(f"_ewald_bridge.set_enabled({pipeline_name}, {int(step_id)}, {bool(on)})")


def _cell_mark(line: str, on_cell) -> bool:
    """Pass a ``CELL_MARK`` line of :func:`ewald.kernel_bridge.run` to ``on_cell``; False for other lines."""
    from .kernel_bridge import CELL_MARK

    if not line.startswith(CELL_MARK):
        return False
    try:
        mark = json.loads(line[len(CELL_MARK):])
        on_cell(str(mark["id"]), bool(mark["running"]))
    except (ValueError, KeyError, TypeError):
        pass
    return True


def _short(python: str | None) -> str:
    """A readable name for an interpreter: its environment folder (``ml`` for .../envs/ml/bin/python)."""
    if not python:
        return "Python"
    if os.path.abspath(python) in (os.path.abspath(sys.executable), os.path.abspath(python_executable())):
        return "This Python"
    parts = os.path.normpath(python).split(os.sep)
    env = parts[-3] if len(parts) >= 3 and parts[-2] in ("bin", "Scripts") else parts[-2] if len(parts) >= 2 else python
    return f"Python ({env})"


def _Specs(python: str):  # noqa: N802 - built lazily so importing ewald.kernel needs no jupyter_client
    from jupyter_client.kernelspec import KernelSpec, KernelSpecManager

    class Specs(KernelSpecManager):
        """One kernel spec: ipykernel in the given Python."""

        def get_kernel_spec(self, kernel_name, *args, **kwargs):
            return KernelSpec(argv=[python, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                              display_name=_short(python), language="python")

    return Specs()


class KernelSource:
    """Pipeline source whose frames the kernel computes (the kernel's ``pipe`` with all its steps)."""

    def __init__(self, kernel: Kernel, pipeline_name: str = "pipe", num_frames: int = 0):
        self.kernel, self.pipeline_name, self._num_frames = kernel, pipeline_name, num_frames

    @property
    def num_frames(self) -> int:
        return self._num_frames

    def compute(self, frame: int):
        data = self.kernel.frame(self.pipeline_name, frame)
        data.attributes.setdefault("SourceFrame", frame)
        return data


def kernel_pipeline(kernel: Kernel, pipeline_name: str = "pipe", num_frames: int = 0):
    """A local Pipeline over the kernel's ``pipe``: its frames come from the kernel; steps added
    here (display steps from the GUI) run locally on top."""
    from .pipeline import Pipeline

    pipe = Pipeline(KernelSource(kernel, pipeline_name, num_frames))
    pipe.kernel = kernel
    return pipe

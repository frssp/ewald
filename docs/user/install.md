# Install

ewald needs Python 3.10 or newer. A C++17 compiler is recommended: `pip` uses it to build the
native extension `ewald._native` (CNA, PTM, Voronoi, centrosymmetry, elastic strain and grain segmentation kernels ported
from OVITO)
during installation. On Linux that is gcc or clang, on macOS the Xcode command line tools
(`xcode-select --install`), on Windows the Microsoft C++ Build Tools.

```bash
git clone https://github.com/frssp/ewald
cd ewald
pip install -e .              # core: readers, modifiers, offscreen rendering, CLI
```

## Without a C++ compiler

When no compiler is found (on Windows: `error: Microsoft Visual C++ 14.0 or greater is required`),
the install still finishes, without `ewald._native`, and pip prints a warning box when run with
`-v`. Everything works except these modifiers, which stop with an error that says how to fix it:

- `PolyhedralTemplateMatching`
- `VoronoiAnalysis`
- `CentroSymmetry(mode="matching")` (the default `conventional` mode works)
- `CommonNeighborAnalysis(mode="interval")` (adaptive and fixed-cutoff CNA fall back to Python)
- `ElasticStrain`, `GrainSegmentation` and `IdentifyFCCPlanarFaults`

Edit › Preferences › Compute lists `ewald._native` as missing, and the GUI's Log tab says so at
startup. To add it later, install a compiler and run `pip install -e .` again. On Windows: install
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/), tick the
workload *Desktop development with C++* (MSVC and the Windows SDK), then open a new terminal so
pip finds it. `EWALD_REQUIRE_NATIVE=1 pip install -e .` makes a failed C++ build an error instead
of a warning; CI and the release wheels use it.

Building `ewald._native` compiles about 50 C++ files, in parallel on every CPU core (set
`EWALD_BUILD_JOBS=N` to use fewer). pip and uv print nothing meanwhile, so `uv pip install -e .`
can sit at "Preparing packages" for a minute or more; add `-v` to watch the compiler. uv rebuilds
it whenever `pyproject.toml` or `setup.py` changes (for example after a `git pull`). An editable
install picks up changed `.py` files without reinstalling, so reinstall only after the
dependencies or `src/ewald/_csrc/` change.

## From a release

Each GitHub Release carries prebuilt wheels with `ewald._native` included, so no compiler is
needed: Linux (x86_64), macOS (arm64 and Intel) and Windows, for Python 3.10 to 3.13. Download
the one for your platform and Python from the release page, then

```bash
pip install "ewald-0.2.0-cp312-cp312-win_amd64.whl[gui]"
```

or install a tagged version straight from the repository (this builds from source):

```bash
pip install "ewald[gui] @ git+https://github.com/frssp/ewald@v0.2.0"
```

Windows releases also carry installers that need no Python of your own
([Windows release](../developer/windows-release.md)):

- `ewald-X.Y.Z-win64-online-setup.exe` (small, the default): installs a private Python and then
  downloads ewald and its packages with pip, so plugins install like in any Python. Needs the
  internet during setup (a proxy that re-signs HTTPS is fine: pip trusts the Windows certificate
  store); a checkbox adds NVIDIA GPU support.
- `ewald-X.Y.Z-win64-setup.exe` (or `-portable.zip`): the standalone app with everything
  inside, for PCs without internet. GPU compute on an NVIDIA card is installed later from the
  app: Preferences › Compute › Optional components › Install (about 1.5 GB download, needs only
  the NVIDIA driver; [GPU compute](gpu.md)). MP4, AVI and MOV movies need ffmpeg, which the app
  also installs when asked: File › Export › Movie offers "Install ffmpeg" the first time (about
  40 MB download), as do Preferences › Compute › Optional components and `ewald.exe movie
  --install`; GIF and PNG sequences need nothing. `ewald --version` prints the
installed version; what changed between versions is in
[CHANGELOG.md](https://github.com/frssp/ewald/blob/main/CHANGELOG.md).

## Open in EWALD buttons on web pages

A web page (a results server, a lab wiki) can open a calculation in EWALD with an "Open in
EWALD" button, an `ewald://` link ([Links from web pages](gui.md#links-from-web-pages)). For that
the operating system must know that `ewald://` links go to EWALD:

- **Windows installers and EWALD.app (macOS)** register it during setup; nothing to do.
- **pip install (Windows, Linux)**: start the EWALD GUI once. When no installed EWALD handles
  `ewald://` links, or the one registered is gone (a deleted or moved virtual environment), it
  registers itself for your user, without admin rights, and says so in the status bar. An
  EWALD that already handles the links, such as the installer's, keeps them. Preferences ›
  General › Register ewald:// links at start turns this off. To register by hand instead, or to
  move the links to this install, run in the Python where EWALD is installed

  ```bash
  python -m ewald register-links
  ```

  It prints which program opens the links (`... ewald-gui.exe "%1"` on Windows, a desktop entry
  on Linux); `--remove` undoes it. pip itself cannot register anything: a wheel runs no code
  when it is installed.

Check on Windows with `reg query HKCU\Software\Classes\ewald /s` (the key is missing when
nothing is registered). When a button does nothing, the link is not registered; when EWALD opens
but refuses the link, the reader plugin for that location (for example `simagent:`) is not
installed.

## Extras

The plain install already has almost every feature that needs no Qt, GPU or OVITO: symmetry
(spglib), H5MD/vaspout.h5/MDTraj HDF5 (h5py), Ask AI with every provider (anthropic, openai), kernels for notebooks whose cells run in
another Python (jupyter_client, ipykernel; [Kernels](notebooks.md#kernels)), and files on SSH
hosts (paramiko, keyring). Only heavy or platform-specific parts are extras:

| Extra | Adds | Install |
|---|---|---|
| `gui` | desktop app (PySide6, pyvistaqt, qtconsole) | `pip install -e ".[gui]"` |
| `gpu` | `device="cuda"` through CuPy (NVIDIA, CUDA 12) | `pip install -e ".[gpu]"` |
| `opencl` | `device="opencl"`: the ray tracer on Intel, AMD or NVIDIA GPUs (pyopencl) | `pip install -e ".[opencl]"` |
| `metal` | `device="metal"`: the ray tracer on a Mac's GPU (PyObjC's Metal; installs nothing elsewhere) | `pip install -e ".[metal]"` |
| `movie` | MP4/AVI/MOV export with a bundled ffmpeg (imageio-ffmpeg, about 170 MB); GIF and PNG need nothing, and an `ffmpeg` on PATH works without it. Preferences › Compute › Optional components can install it | `pip install -e ".[movie]"` |
| `mcp` | `ewald mcp`, the MCP server for Claude Desktop/Claude Code (mcp and its 12 packages) | `pip install -e ".[mcp]"` |
| `formats` | GROMACS XTC/TRR, DCD, NetCDF through MDAnalysis | `pip install -e ".[formats]"` |
| `ovito` | `DislocationAnalysis` (DXA) and `OvitoModifier`; the `ovito` wheel pins its own PySide6, so install it in the same command as `gui` | `pip install -e ".[gui,ovito]"` |
| `all` | `gui`, `movie`, `mcp`, `formats`, `ovito`, `opencl` and `metal` together (not `gpu`) | `pip install -e ".[all]"` |
| `dev` | pytest | `pip install -e ".[dev]"` |

For a desktop, `pip install -e ".[all]"` is the usual command; add `gpu` on a machine with an
NVIDIA GPU: `pip install -e ".[all,gpu]"`. On a cluster without a display, the plain
`pip install -e .` is enough. The old extras `symmetry`, `llm`, `kernel` and `remote`
still work in existing commands and add nothing.

The GUI uses PySide6 only. PyQt5 or PyQt6 in the same environment is harmless as long as nothing
imports them before the GUI starts; if something does (matplotlib's Qt backend, IPython's
`%gui qt`), `ewald gui` stops with a message saying so. `import ewald.gui` sets `QT_API=pyside6`,
so importing it first makes matplotlib, QtPy and IPython pick PySide6 too.

The `gui` extra installs `PySide6-Essentials` (QtCore, QtGui, QtWidgets, QtSvg, QtOpenGL), not the
`PySide6` metapackage, whose Addons, WebEngine and Pdf wheels add about 450 MB that EWALD never
imports. ovito pins `PySide6-Essentials` as well, so `pip install ovito` after the GUI may move
PySide6 to the version ovito wants but leaves no mismatched halves; installing both extras in one
command (`pip install -e ".[gui,ovito]"`) picks that version right away. An environment that already
has the full `PySide6` keeps working.

If your CUDA is not 12.x, install the matching CuPy wheel yourself (for example
`pip install cupy-cuda11x`) instead of the `gpu` extra. [GPU compute](gpu.md) explains how
to check that the GPU is used.

## Linux: GUI system libraries

The PySide6 wheel bundles Qt itself, but Qt's X11 platform plugin loads a few system libraries
that minimal installs lack. On Debian/Ubuntu:

```bash
sudo apt install libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 \
    libxcb-render-util0 libxcb-image0 libxcb-randr0 libegl1 libgl1 libfontconfig1 libdbus-1-3
```

On Fedora: `sudo dnf install xcb-util-cursor xcb-util-wm xcb-util-keysyms xcb-util-image
xcb-util-renderutil libxkbcommon-x11 mesa-libEGL`. `ewald gui` checks for the xcb libraries
before it creates the window and names the missing packages, instead of Qt's
"xcb-cursor0 or libxcb-cursor0 is needed" abort.

## macOS

ewald runs on Apple Silicon (arm64) and Intel (x86_64) Macs with macOS 12 or newer. Use a Python
from python.org, Homebrew (`brew install python@3.12`) or Miniforge, not the system
`/usr/bin/python3`, and install the Xcode command line tools once so pip can build `ewald._native`
with Apple clang:

```bash
xcode-select --install
python3.12 -m venv ~/ewald-env && source ~/ewald-env/bin/activate
git clone https://github.com/frssp/ewald && cd ewald
pip install -e ".[gui]"
ewald gui
```

The C++ extension needs no OpenMP (it uses `std::thread`), so Homebrew's `libomp` is not needed.
Without the command line tools the install finishes without `ewald._native`, as described
[above](#without-a-c-compiler). Every dependency has arm64 and x86_64 wheels; on Intel Macs pip
picks numba 0.62, the last release with x86_64 macOS wheels.

In the GUI, shortcuts written with Ctrl in this manual use Cmd (Cmd+K for the command palette,
Cmd+O to open), Preferences is in the EWALD menu (Cmd+,), and the menu bar shows EWALD instead
of Python. The viewport draws with Apple's OpenGL 4.1 (on top of Metal on Apple Silicon).
Analysis computes on
the CPU: the `gpu` extra installs nothing on macOS, and `device="auto"` picks the CPU
([GPU compute](gpu.md#macos)).

A standalone EWALD.app in a .dmg, which needs no Python and opens files from Finder (Open With,
or a drop on its Dock icon), is planned ([macOS release](../developer/macos-release.md)); none
has been published yet.

## Troubleshooting the GUI

**`undefined symbol: ..., version Qt_6_PRIVATE_API` (or `Qt_6`) when PySide6 is imported.** Two
Qt versions got mixed: a system Qt (for example Qt 6.4 from apt, `/lib/x86_64-linux-gnu/libQt6DBus.so.6`)
was loaded next to the newer Qt bundled with the PySide6 wheel. The usual cause is an
`LD_LIBRARY_PATH` that lists system directories such as `/lib`, `/usr/lib`, `/usr/lib64` or
`/lib/x86_64-linux-gnu`: directories in `LD_LIBRARY_PATH` are searched before the wheel's own
library path. Remove those entries (the loader searches them anyway, after the wheel's) and keep
only the extra directories you need:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64      # no /lib, /usr/lib, /lib/x86_64-linux-gnu
ewald gui
```

`ewald gui` reports this case and names the offending `LD_LIBRARY_PATH` entries.

**`qt.qpa.plugin: From 6.5.0, xcb-cursor0 or libxcb-cursor0 is needed`.** Install the packages
listed under [Linux: GUI system libraries](#linux-gui-system-libraries).

**`libEGL.so.1: cannot open shared object file`.** `sudo apt install libegl1 libgl1`.

**`ssh -X` (X11 forwarding).** With `DISPLAY=localhost:10.0` and up the window goes through SSH X11
forwarding, whose OpenGL (indirect GLX) is version 1.x. VTK needs 3.2 and used to take the X
connection down with it (`The X11 connection broke`, `XIO: fatal IO error`, `malloc_consolidate()`,
core dump). On a forwarded display `ewald gui` therefore uses the **Legacy GL** viewport, which
draws like VESTA: OpenGL 1.x display lists, so the structure crosses the network once, your own
computer's GPU draws it, and rotating only sends a new camera matrix. Picking, measuring, the view
buttons, styles, legends, color bar cards, atom labels and measurement values work as usual (they
are sent once as pictures); impostor spheres and smooth edges don't (spheres are meshes, and above 400,000 atoms points), and Render still uses the full
renderers offscreen. Preferences › 3D view › Viewport renderer (`auto`, `vtk`, `legacy-gl`) or
`EWALD_VIEWPORT=vtk|legacy-gl` choose it by hand; the setting takes effect at the next start.

If you choose `vtk` on a forwarded display, `ewald gui` first opens a small test window in a child
process; if that fails it retries with Mesa's software OpenGL (`LIBGL_ALWAYS_SOFTWARE=1`, then also
`QT_XCB_GL_INTEGRATION=none`), keeps the first setting that draws and says so, and otherwise stops
with a message instead of crashing. If neither viewport works, or for large systems, the options
in order are:

1. Run ewald on your own computer and open the cluster's files over SSH:
   `ewald gui user@cluster:/scratch/run/XDATCAR`, or File › Open from › Remote file (SSH). Only the
   frames you look at are transferred.
2. A remote desktop that renders with the cluster's GPU: TurboVNC + VirtualGL (`vglrun ewald gui`),
   X2Go, NoMachine, or an Open OnDemand desktop.
3. Mesa software OpenGL on the cluster, if the automatic fallback finds none
   (RHEL/Rocky 9: `sudo dnf install mesa-dri-drivers mesa-libGL`; Debian/Ubuntu: `libgl1-mesa-dri`),
   then `EWALD_VIEWPORT=vtk LIBGL_ALWAYS_SOFTWARE=1 ewald gui`.
4. No window at all: `ewald render FILE out.png` or the Python API (headless rendering below).

`EWALD_SKIP_GL_PROBE=1` skips the test window (for example when it misjudges a working setup).

**Windows: a virtual machine, Remote Desktop or an old driver.** The 3D view needs OpenGL 3.2.
Without a GPU driver Windows offers only its own OpenGL 1.1 ("GDI Generic"), as in many virtual
machines and Remote Desktop sessions without GPU acceleration. `ewald gui` checks the driver's
OpenGL version at start; below 3.2 it uses the Legacy GL viewport (above) drawn with Qt's software
OpenGL (`opengl32sw.dll`, which comes with PySide6) and says so; pictures are then ray traced (it
sets `EWALD_OPENGL=0`, and the Render page's OpenGL entry is greyed out). Installing the GPU vendor's driver,
or enabling GPU acceleration for Remote Desktop, gives the full view again.
`EWALD_VIEWPORT=vtk` forces the VTK view; `EWALD_SKIP_GL_PROBE=1` skips the check.

**`no display: DISPLAY is not set`.** Qt has no X server to open the window on. `ewald gui` looks
at why and says what to run:

- Logged in over SSH without X11 forwarding: reconnect with `ssh -X user@host` (or `ssh -Y`;
  on a Mac start XQuartz first, on Windows use MobaXterm or VcXsrv). `echo $DISPLAY` should then
  print `localhost:10.0` or similar; if it stays empty, the server needs `X11Forwarding yes` in
  `/etc/ssh/sshd_config` and the `xauth` package. Often faster: run ewald on your own computer and
  open the files over SSH (`ewald gui user@host:/path/to/file`).
- On the desktop machine, but inside tmux/screen, under `sudo`, or in an IDE's remote terminal:
  these don't pass the desktop's `DISPLAY` on. `ls /tmp/.X11-unix` shows the running X servers
  (`X0` is `:0`); `export DISPLAY=:0` and start again, or start from the desktop's own terminal
  without `sudo`.
- A Wayland session: `export WAYLAND_DISPLAY=wayland-0` (the name in `$XDG_RUNTIME_DIR`), or
  `DISPLAY=:0` for its XWayland.
- No display at all (a compute node): a remote desktop, `xvfb-run -a ewald gui` for screenshots
  and tests, or `ewald render FILE out.png`.

## Headless machines

`pipe.render()` and `ewald render` work without a display. When no OpenGL context can be opened
(Linux without `DISPLAY` and without EGL or OSMesa, as on most cluster nodes), the default renderer
is the built-in ray tracer, which needs no OpenGL; asking for `renderer="opengl"` there raises a
`RuntimeError` instead of letting VTK abort Python. For the OpenGL renderer on such a machine,
install an offscreen OpenGL such as OSMesa (`apt install libosmesa6`) or EGL, or run under a
virtual display with `xvfb-run -a python script.py`. `EWALD_OPENGL=0` or `1` overrides the check.

## Updating

Help › Check for updates asks GitHub for the newest EWALD, shows how far this install is behind
(the commits since, or the release notes) and, with "Update and restart", updates it and opens
EWALD again with the saved notebooks. `ewald update --check` says the same in a terminal and
`ewald update` updates. Preferences › General › Update from chooses what counts as newest:
`main` (the newest commit) or `release` (the latest GitHub release); `auto` takes main for a git
checkout or an install from main, and releases for wheels and the standalone app. Check for
updates daily asks once a day in the background; it is off, so EWALD never goes online by itself.

What the update does depends on how EWALD was installed:

| Install | Update |
|---|---|
| git checkout, `pip install -e .` | `git fetch` of main, then a fast-forward; `pip install -e .` again only when the C++ part (`src/ewald/_csrc/`), `setup.py` or `pyproject.toml` changed. A checkout on another branch, with its own commits or with local changes to files the update touches, is left for you to update by hand |
| `pip install git+https://...` or a wheel | the release wheel for this Python, or a wheel built from GitHub's source archive (a C++ compiler is needed for that, as for the first install) |
| Windows installer (`setup.exe`) | the latest release's installer, started once EWALD has closed |
| portable zip, macOS and Linux apps | the release page, to download the new version |

Downloads and builds run while EWALD stays open, with their output in the dialog; a failure
there leaves EWALD unchanged. Windows does not let pip or git replace files that a running
program holds (`ewald.exe`, the loaded C++ extension), so replacing the files waits until EWALD
has closed: a small helper does it (on Windows in a console window that closes by itself), then
starts EWALD again, which says in the status bar that it was updated, or shows the log
(`update.log` in the settings folder's `update` folder) when something failed. An environment made by uv
(no pip) builds and installs with uv.

## After updating

`git pull` followed by `pip install -e .` rebuilds the native extension. The extension is not
rebuilt automatically, so skipping the reinstall after an update that touched the C++ code
gives import errors or old results.

The first start of `ewald gui` after an install or update is much slower than later ones:
Python compiles its bytecode, numba compiles the analysis kernels into its
cache, and macOS (Gatekeeper) or Windows Defender checks each new native library of Qt, VTK and
numba before it loads. EWALD shows a "Preparing EWALD" notice during that start. It compares the
versions of EWALD, Python and the big libraries (and EWALD's source files, for an editable
install) with those of the last start, stored in `startup.json` in the settings folder, so the
notice comes back after the next update.

## Checking the install

```bash
ewald info tests/data/vasp/POSCAR      # any structure file works
```

Edit › Preferences › Compute in the GUI lists every optional component, whether it is
installed and which version.

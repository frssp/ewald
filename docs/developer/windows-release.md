# Windows binary distribution

Plan and how-to for shipping ewald on Windows. The build is
`.github/workflows/windows-release.yml`; the packaging files are in `packaging/windows/`.

## What ships

Each release produces three kinds of files, all attached to a GitHub Release when a `v*` tag is pushed.

| File | For | Contents |
|---|---|---|
| `ewald-X.Y.Z-cp3XX-cp3XX-win_amd64.whl` (3.10 to 3.13) | people with their own Python | the package with the compiled `ewald._native`; `pip install <wheel>[gui,gpu]` |
| `ewald-X.Y.Z-win64-setup.exe` and `-portable.zip` | people without Python, or offline | standalone app: `ewald-gui.exe` (viewer) and `ewald.exe` (CLI and script runner); GPU compute is installed from the app (see CUDA below) |
| `ewald-X.Y.Z-win64-online-setup.exe` | everyone else without Python (the default) | a private Python; pip downloads ewald and its dependencies during setup (see below) |

The wheels are the main channel for scripting work: they behave exactly like the source install, and
`pip install cupy-cuda12x`, `ovito`, `anthropic` and so on just work next to them. The standalone app
is for opening files and making figures on a machine without a Python setup.

## Packaging tool: PyInstaller (one folder)

PyInstaller in one-folder mode, with two executables sharing one `_internal/` folder
(`packaging/windows/ewald.spec`):

- `ewald-gui.exe`, windowed, opens the main window (`ewald-gui.exe file.lammpstrj` works, so file
  associations can point at it);
- `ewald.exe`, console, the normal CLI (`ewald render`, `ewald info`, ...) plus `ewald run script.py`
  and `ewald python`, which run user scripts with the bundled interpreter, like OVITO's `ovitos`.

Why PyInstaller: its hooks (and pyinstaller-hooks-contrib) already cover every heavy dependency we
have: PySide6, VTK/PyVista, numba/llvmlite, SciPy, matplotlib, IPython/qtconsole, CuPy. It builds in
about two minutes. One-folder starts fast (one-file unpacks 1 GB to a temp dir on every launch) and
triggers fewer antivirus false positives.

Alternatives considered:

- Nuitka: compiles modules to C, which breaks numba (`@njit` needs real Python functions and source)
  unless ewald is excluded, and builds take tens of minutes with SciPy/VTK. No gain for us.
- Briefcase (MSI via WiX): fine for plain apps, but less control over VTK/numba collection and no
  console + windowed pair from one bundle.
- conda `constructor`: ships a real conda environment, so users could `conda install` more packages,
  but needs an ewald conda package and a conda-forge build of everything first. Worth revisiting
  only if the standalone app has to grow a package manager.

Frozen-app specifics, already handled in the spec and runtime hook:

- `ewald` is collected as `.py` plus bytecode (`module_collection_mode="pyz+py"`), because numba's
  `cache=True` finds functions through their source files. Numba then caches compiled kernels in the
  user cache dir (`%LOCALAPPDATA%\numba`), so the install folder can stay read-only.
- `debugpy` is excluded: ipykernel imports it optionally, and its vendored pydevd tree breaks frozen.
  Without this the IPython console silently falls back to the plain console.
- The app bundles pip and setuptools (D76). `ewald.exe` takes python's command lines (`-m`, `-c`,
  a script path), so the Plugins side bar installs pip plugins with
  `ewald.exe -m pip install --prefix "%LOCALAPPDATA%\ewald\python" --no-build-isolation --constraint <pins> ...`
  (`plugin_catalog.frozen_pip_command`). The pins are every bundled distribution at its version,
  so a plugin's dependencies never replace the app's numpy or Qt (pip says so if a plugin needs a
  newer one). The runtime hook puts `%LOCALAPPDATA%\ewald\python\Lib\site-packages` on `sys.path`.
  Without git on the PC, GitHub `git+https` sources are fetched as GitHub's zip of the pinned commit.
  Any package can be added the same way from a terminal: `ewald.exe -m pip install --prefix ... <pkg>`.
  The CI smoke step `packaging/windows/smoke_pip.py` installs ewald-plumed both ways.
- Older add-ons in `%LOCALAPPDATA%\ewald\site-packages` (installed with `pip install --target`
  from a separate Python 3.12) are still on `sys.path`, as is *Extra module paths* (`python.extra_paths`).

## Online installer (D79)

`packaging/windows/ewald-online.iss`, built by the `online` job. It ships only Python 3.12 (the
`tools\` folder of python.org's NuGet package `python`, a full CPython with pip) and the icon. Setup
copies it to `{app}\python` (per user: `%LOCALAPPDATA%\Programs\ewald-python`), then runs
`python -m pip install "ewald[gui] @ <this release's cp312 wheel on GitHub>"`; everything else
comes from PyPI. The *NVIDIA GPU support* task adds `cupy-cuda12x[ctk]` (CuPy with the CUDA 12
libraries as wheels). pip's output scrolls under the progress bar and goes to `{app}\install.log`;
a failed install says to check the network or use the offline installer, and exits with code 1.

The shortcuts and file association run `python\pythonw.exe -m ewald gui`. The app is not frozen, so
the Plugins side bar uses the normal `python -m pip install` into that Python (no `--prefix`, no
constraints), and `pymatgen`, `mp-api` or anything else a notebook needs installs the same way
(`ewald command prompt` in the Start menu has that Python on `PATH`). Uninstall removes the whole
`python` folder, including what pip put there. It installs next to the offline app (different
AppId and folder).

Why both: the online setup is small and gives a real Python environment, but needs the network
during setup and resolves the dependencies on the user's PC; the offline app works anywhere
(company PCs without internet, firewalls that block PyPI). pip 24.2 and later trusts the Windows
certificate store (truststore) and requests reads the Windows proxy settings, so networks that
re-sign HTTPS work, but a network that blocks pypi.org or files.pythonhosted.org does not.

`/SOURCE=<wheel path or URL>` installs another wheel (the CI smoke step installs the wheel it just
built, silently: `/VERYSILENT /SUPPRESSMSGBOXES /CURRENTUSER /DIR=...`), then runs `smoke.py`
with that Python.

## CUDA

There is one standalone app (D80, 2026-10-28). It never bundles CuPy: GPU compute is an
installable feature. Preferences › Compute › Optional components › *GPU compute (CUDA, NVIDIA)*
› Install (or `ewald.exe gpu --install`) runs the bundled pip, the same way the Plugins side bar
installs plugins (`plugin_catalog.pip_command`): `cupy-cuda12x[ctk]` goes into the add-on folder
`%LOCALAPPDATA%\ewald\python`, with the CUDA 12 libraries as wheels (`cuda-toolkit`: NVRTC, which
compiles our `RawKernel` neighbor-list source, cuFFT for the MSD FFT, cuBLAS/cuSOLVER for
`linalg` in the local-order modifiers, cuRAND, cuSPARSE), about 1.5 GB. `ewald.backend.cuda_dll_dirs`
puts each `nvidia/*/bin` folder on the DLL search path before CuPy loads. The user needs only an
NVIDIA driver new enough for CUDA 12 (R525 or later); no CUDA Toolkit install.

Why not a GPU build: with pymatgen bundled (D79) the GPU setup.exe and zip were about 1.8 GB each,
within 0.3 GB of GitHub's 2 GiB limit per release file, and most machines that open trajectory
files have no NVIDIA GPU. The spec bundles the whole standard library (but tkinter, tests and
the like), so CuPy and plugins that pip installs later find every module they import.

The GitHub runners have no GPU, so CI checks what it can: the `app` job installs GPU compute into
a scratch add-on folder with `ewald.exe gpu --install`, and `packaging/windows/smoke_gpu.py` checks
that a new process imports CuPy from there, finds the CUDA DLL folders and falls back to the CPU
for `device="auto"`. A real GPU check is a manual step before announcing it (`ewald run` on a
script with `device="cuda"` on an NVIDIA machine). The online installer keeps its GPU checkbox,
which installs the same packages during setup.

DXA (`ovito`) is not bundled: the `ovito` wheel pins its own PySide6 and is redistributed under its
own terms. Users who need DXA install it into the add-on folder, or use the wheel install.

## Size

The `Size` step at the end of the `app` job lists the biggest folders and files of the build.
`packaging/bundle_excludes.py` leaves out the VTK modules nothing imports (`VTK_UNUSED`: the
VTK-m/Viskores accelerators, CFD/geoscience readers, VR and testing; on Linux 554 MB of VTK
became 429 MB), and `tests/test_packaging.py` checks that ewald, the GUI and pyvista import none
of them. The specs build with `noarchive=True`: the bytecode lies as files in `_internal/`, shared
by `ewald.exe` and `ewald-gui.exe`, where a PYZ archive was embedded in each (62 MB apiece). On
Linux both changes together took the gzip-compressed folder from 536 MB to 431 MB; on Windows
(2026-10-28, with the whole standard library now bundled) the setup.exe went from 294 MB to
204 MB and the zip from 396 MB to 322 MB (the folder is 1.0 GB).

D128 (2026-12-11) took out two more pieces. Movie export's ffmpeg (imageio-ffmpeg, an 84 MB
`ffmpeg.exe`) is no longer bundled: the build installs `.[gui,mcp]` without the `movie` extra,
the spec excludes the module and its metadata (`ON_DEMAND`, so pip does not think it is
installed), and the app installs it into the add-on folder when asked, like GPU compute: File ›
Export › Movie offers "Install ffmpeg" (or "Save as GIF") when an MP4/AVI/MOV has no ffmpeg,
and Preferences › Compute › Optional components and `ewald.exe movie --install` do the same.
The `app` job checks it with `packaging/windows/smoke_movie.py` before and after
`ewald.exe movie --install`. Second, `drop_unused_qt` removes Qt pieces that PyInstaller's Qt
hooks collect but nothing loads: the virtual keyboard input context and the Lottie vector image
plugin link Qt Quick, which links QML (Qt6Quick, Qt6Qml, QmlModels, QmlMeta, WorkerScript,
VirtualKeyboard, about 20 MB on Windows), plus Qt PDF, Data Visualization and Qt's translations
(about 7 MB; EWALD installs no QTranslator). `tests/test_packaging.py` checks the file filter on
Windows, Linux and macOS paths and that the GUI imports none of these modules. On Linux the
gzip-compressed folder went from 470 MB to 400 MB (the Linux ffmpeg is 165 MB); the Windows
numbers come with the next `windows-release.yml` run. Still big and needed: llvmlite (115 MB,
numba), VTK (230 MB), the Qt that remains and `opengl32sw.dll` (20 MB, software OpenGL for PCs
without a GPU driver). plotly (34 MB) comes only through pymatgen's plotting modules.

## Installer: Inno Setup

`packaging/windows/ewald.iss`, built with `iscc` in CI. Per-user install by default (no admin,
`%LOCALAPPDATA%\Programs\ewald`; the dialog still offers all-users), Start-menu entries for the
viewer and an "ewald command prompt", and three optional tasks: desktop shortcut, "Open with" for
`.lammpstrj` / `.dump`, and adding `ewald.exe` to PATH (removed again on uninstall). The portable zip
is the same folder for people who do not want an installer.

Inno Setup over MSI/WiX: one readable script, free, no admin needed, and LZMA2 makes the installer
noticeably smaller. MSI only matters for fleet deployment through Group Policy, which we do not need.

## Code signing

Not now. The repo is private and the audience is the owner and a few colleagues; unsigned builds show
a SmartScreen "Windows protected your PC" prompt once ("More info" then "Run anyway").

If the app goes to more people: Azure Trusted Signing (about USD 10 a month, identity validation,
signing from GitHub Actions with `azure/trusted-signing-action`, no hardware token) is the cheapest
route that builds SmartScreen reputation. Classic OV certificates now require an HSM or cloud key, so
they cost more for the same result, and EV no longer skips SmartScreen. Signing would sign both
executables in `dist/ewald` before `iscc`, then the installer itself.

## Release workflow

`.github/workflows/windows-release.yml`:

1. `wheels`: cibuildwheel builds cp310 to cp313 win_amd64, `delvewheel` vendors the C++ runtime
   (`msvcp140.dll`) that the pybind11 extension needs, and each wheel is test-imported.
2. `app` (matrix `cpu`, `gpu`, Python 3.12): install `.[gui]` (+ CuPy and CUDA wheels for `gpu`),
   PyInstaller, then smoke tests against the frozen app: `ewald.exe info`, `ewald.exe run
   packaging/windows/smoke.py` (LAMMPS/VASP/ASE readers, the C++ extension, numba neighbor list,
   CNA, OpenGL render under Mesa, the numba ray tracer, the main window with the IPython console),
   and `ewald-gui.exe` launched with `EWALD_SMOKE_TEST=1`, which quits after the window is up. Then
   `iscc` and the portable zip.
3. `release` (tags only): attaches all wheels, installers and zips to a GitHub Release with
   generated notes.

It runs only on manual dispatch (Actions › Windows release › Run workflow, or `gh workflow run
windows-release.yml --ref <branch or tag>`), to save Actions minutes and storage (the repo is
private, so both count against the account quota). Dispatched on a `v*` tag it also runs `release`.
Non-release artifacts are kept 3 days. To re-enable automatic runs, add `push: tags: ["v*"]` and a
`pull_request:` trigger with the packaging `paths` back under `on:`; pull-request runs build only
the CPU app. A tag
must match `ewald.__version__`, or the build fails.

To cut a release, follow [Releases](release.md): bump `__version__` in `src/ewald/__init__.py`
(`pyproject.toml` reads it), add the CHANGELOG section, run `packaging/release_check.py`, merge,
push a `v*` tag and dispatch this workflow and `release.yml` on it.

## Later

- Size: VTK is about half the folder. Excluding VTK modules we never import (IO formats, charts,
  web, parallel) with an explicit list could cut a few hundred MB; do it with the smoke test as the
  guard.
- A version resource for the executables (the app icon, `src/ewald/assets/icon/ewald.ico`, is
  already used by the spec and the installer; `EWALD_ICON=path.ico` overrides it).
- Software OpenGL fallback for machines without OpenGL 3.2 (remote desktop, some VMs): ship Mesa's
  `opengl32.dll` in a subfolder and copy it next to the executables behind a `--software-gl` switch.
- In-app update check against the latest GitHub Release.

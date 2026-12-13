"""Updating EWALD from its GitHub repository: Help › Check for updates and ``ewald update``.

How an install is updated depends on how it was made (:func:`current`):

- ``editable``: a git checkout installed with ``pip install -e .``. ``git fetch`` of main runs
  while EWALD is open; the fast-forward, and ``pip install -e .`` when the C++ part or the
  package metadata changed (``src/ewald/_csrc/``, ``setup.py``, ``pyproject.toml``), run after
  it has closed.
- ``git`` / ``wheel``: ``pip install git+https://...`` or a wheel. The new wheel is downloaded
  (a release asset that fits this Python) or built from GitHub's source archive while EWALD is
  open; installing it runs after EWALD has closed.
- ``frozen``: the standalone app. The Windows installer of the latest release is downloaded and
  started once EWALD has closed; other builds (portable zip, macOS, Linux) open the release page.

Windows does not let a program replace files that a running program holds (``ewald.exe`` of a
console script, the loaded ``_native`` extension), so every step that replaces files runs in
:mod:`ewald.update_helper`, a standard-library script started from a copy outside the package,
which waits until EWALD has exited, runs the commands, records the result for the next start
(:func:`take_result`) and starts EWALD again. Nothing here touches the network until a check is
asked for (the GUI's daily check is off by default, ``general.check_updates``).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

REPO = "frssp/ewald"
API = f"https://api.github.com/repos/{REPO}"
PAGE = f"https://github.com/{REPO}"
CHANNELS = ("auto", "main", "release")
# files whose change means `pip install -e .` again (the C++ extension, dependencies, entry points)
REBUILD_PATHS = ("src/ewald/_csrc/", "setup.py", "pyproject.toml")
NOTES_MAX = 40


class UpdateError(RuntimeError):
    """An update cannot go on; the message says why and what to do instead."""


# ---------------------------------------------------------------- where state is kept
def update_dir() -> Path:
    """``<config dir>/update``: downloads, the helper's job, log and result."""
    from .settings import config_dir

    return Path(config_dir()) / "update"


def _state_path() -> Path:
    return update_dir() / "installed.json"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------- what is installed
@dataclass
class Install:
    """How this EWALD was installed (see the module docstring for the kinds)."""
    kind: str                    # editable | git | wheel | frozen | unknown
    version: str
    commit: str = ""             # full commit id when known
    path: str = ""               # editable: the git checkout; frozen: the app folder
    branch: str = ""             # editable: checked-out branch; git: the revision pip was asked for
    channel: str = ""            # the channel the last update here followed (installed.json)
    installer: bool = False      # frozen Windows app installed by setup.exe (has an uninstaller)

    def describe(self) -> str:
        sha = f" at {self.commit[:7]}" if self.commit else ""
        if self.kind == "editable":
            return f"EWALD {self.version}, git checkout{sha} (branch {self.branch or '?'}) in {self.path}"
        if self.kind == "git":
            ref = f" @{self.branch}" if self.branch else ""
            return f"EWALD {self.version}, pip install from GitHub{ref}{sha}"
        if self.kind == "wheel":
            return f"EWALD {self.version}, pip install{sha}"
        if self.kind == "frozen":
            return f"EWALD {self.version}, standalone app" + (" (installed)" if self.installer else "") + f" in {self.path}"
        return f"EWALD {self.version} (not installed with pip)"


def file_url_path(url: str, windows: bool | None = None) -> str:
    """The local path of a ``file://`` URL as pip writes it in ``direct_url.json``
    (``file:///C:/Users/...`` on Windows)."""
    windows = sys.platform == "win32" if windows is None else windows
    parts = urllib.parse.urlsplit(url)
    path = urllib.parse.unquote(parts.path)
    if windows:
        import ntpath

        if parts.netloc and parts.netloc.lower() != "localhost":
            return ntpath.normpath("\\\\" + parts.netloc + path)          # \\server\share
        if re.match(r"^/[A-Za-z]:", path):
            path = path[1:]
        return ntpath.normpath(path)
    return path


def _git() -> str | None:
    return shutil.which("git")


def _run_git(path: str, *args: str, timeout: float = 30.0) -> str:
    git = _git()
    if git is None:
        raise UpdateError("git is not installed")
    out = subprocess.run([git, "-C", path, *args], capture_output=True, encoding="utf-8", errors="replace",
                         timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if out.returncode:
        raise UpdateError(f"git {' '.join(args)}: {(out.stderr or out.stdout).strip()}")
    return out.stdout.rstrip()   # keep the leading blank of `git status --porcelain`


def _same_path(a: str, b: str) -> bool:
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except (OSError, ValueError):
        return False


def current() -> Install:
    """How this EWALD is installed, from ``direct_url.json`` (PEP 610), git and installed.json."""
    from . import __version__
    from .interpreter import is_frozen

    if is_frozen():
        folder = Path(sys.executable).parent
        installer = sys.platform == "win32" and any(folder.glob("unins*.exe"))
        return Install("frozen", __version__, path=str(folder), installer=installer)
    import importlib.metadata

    try:
        dist = importlib.metadata.distribution("ewald")
        info = json.loads(dist.read_text("direct_url.json") or "{}")
        version = dist.version or __version__
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return Install("unknown", __version__)
    url = info.get("url", "")
    if info.get("dir_info", {}).get("editable"):
        path = file_url_path(url) if url.startswith("file:") else ""
        commit = branch = ""
        if path and Path(path, ".git").exists() and _git():
            try:
                commit = _run_git(path, "rev-parse", "HEAD")
                branch = _run_git(path, "rev-parse", "--abbrev-ref", "HEAD")
            except (UpdateError, OSError, subprocess.SubprocessError):
                pass
        return Install("editable", version, commit, path, branch)
    if vcs := info.get("vcs_info"):
        return Install("git", version, vcs.get("commit_id", ""), branch=vcs.get("requested_revision", ""))
    state = _read_json(_state_path())
    if url.startswith("file:") and state.get("wheel") and _same_path(file_url_path(url), state["wheel"]):
        return Install("wheel", version, state.get("commit", ""), channel=state.get("channel", ""))
    return Install("wheel", version)


def resolve_channel(install: Install, setting: str = "auto") -> str:
    """``main`` (the newest commit) or ``release`` (the latest GitHub release). The standalone
    app only has releases; "auto" follows main for git checkouts and installs from main, and
    releases for wheels and tags (``v0.2.0``)."""
    if install.kind == "frozen":
        return "release"
    if setting in ("main", "release"):
        return setting
    if install.kind == "editable":
        return "main"
    if install.kind == "git":
        return "release" if re.match(r"^v?\d+(\.\d+)+", install.branch or "") else "main"
    return install.channel if install.channel in ("main", "release") else "release"


# ---------------------------------------------------------------- GitHub
def _request(url: str) -> urllib.request.Request:
    from .plugin_catalog import _request as request

    req = request(url)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("User-Agent", "ewald-updater")
    return req


def get_json(path: str, timeout: float = 15.0):
    """``GET {API}{path}`` (a GitHub token from ``GITHUB_TOKEN`` or ``gh`` is used when there
    is one, for the rate limit)."""
    from ._tls import ssl_context

    with urllib.request.urlopen(_request(API + path), timeout=timeout, context=ssl_context()) as r:  # noqa: S310 (fixed host)
        return json.loads(r.read().decode("utf-8"))


def _subject(message: str) -> str:
    return (message or "").strip().splitlines()[0] if (message or "").strip() else ""


@dataclass
class Status:
    """The result of :func:`check`: what is installed, the newest on the channel, and the gap."""
    install: Install
    channel: str
    target: str = ""             # commit id (main) or tag (release)
    version: str = ""            # the release's version; "" for main
    date: str = ""
    newer: bool = False
    behind: int | None = None    # commits on main this install lacks (None: unknown)
    notes: list = field(default_factory=list)   # commit subjects, newest first, or release notes
    url: str = ""                # the page on GitHub
    assets: dict = field(default_factory=dict)  # release asset name -> download URL
    message: str = ""

    def describe(self) -> str:
        if self.channel == "main":
            latest = f"main is at {self.target[:7]} ({self.date[:10]})"
            if not self.newer:
                return f"Up to date: {latest}." + (f" {self.message}" if self.message else "")
            gap = f"{self.behind} commit{'s' if self.behind != 1 else ''} newer" if self.behind else "newer"
            return f"Update available: {latest}, {gap}."
        if not self.newer:
            return f"Up to date: the latest release is {self.target} ({self.date[:10]})."
        return f"Update available: release {self.target} ({self.date[:10]})."


def _parse_version(text: str):
    try:
        from packaging.version import Version

        return Version(text.lstrip("vV"))
    except Exception:   # noqa: BLE001 - no packaging, or not a version: compare numbers
        return tuple(int(n) for n in re.findall(r"\d+", text)[:3])


def check(install: Install | None = None, channel: str | None = None, timeout: float = 15.0,
          get: Callable = None) -> Status:
    """Ask GitHub for the newest EWALD on the channel (``main``/``release``; ``None`` reads
    ``general.update_channel``) and compare it with ``install`` (default :func:`current`)."""
    get = get or (lambda path: get_json(path, timeout))
    install = install or current()
    if channel is None:
        from .settings import load

        channel = load().get("general.update_channel")
    channel = resolve_channel(install, channel or "auto")
    if channel == "release":
        try:
            rel = get("/releases/latest")
        except Exception as e:  # noqa: BLE001
            raise UpdateError(f"could not read the latest release from GitHub: {e}") from e
        tag = rel.get("tag_name", "")
        st = Status(install, "release", tag, tag.lstrip("vV"), rel.get("published_at", ""),
                    url=rel.get("html_url", f"{PAGE}/releases"),
                    assets={a["name"]: a["browser_download_url"] for a in rel.get("assets", [])})
        st.newer = _parse_version(tag) > _parse_version(install.version)
        st.notes = [line for line in (rel.get("body") or "").splitlines() if line.strip()][:NOTES_MAX]
        return st
    try:
        head = get("/commits/main")
    except Exception as e:  # noqa: BLE001
        raise UpdateError(f"could not read main from GitHub: {e}") from e
    sha = head.get("sha", "")
    st = Status(install, "main", sha, date=head.get("commit", {}).get("committer", {}).get("date", ""),
                url=f"{PAGE}/commits/main")
    if install.commit == sha:
        st.behind = 0
        return st
    if install.commit:
        try:
            cmp = get(f"/compare/{install.commit}...{sha}")
        except Exception:  # noqa: BLE001 - a local commit GitHub does not know
            cmp = None
        if cmp is not None:
            state = cmp.get("status")
            st.url = cmp.get("html_url", st.url)
            if state in ("identical", "behind"):
                st.behind = 0
                if state == "behind":
                    st.message = "This install has commits that main does not have."
                return st
            st.newer, st.behind = True, int(cmp.get("ahead_by") or 0)
            st.notes = [_subject(c.get("commit", {}).get("message", "")) for c in reversed(cmp.get("commits", []))][:NOTES_MAX]
            if state == "diverged":
                st.message = "This install also has commits that main does not have."
            return st
    st.newer = True
    try:
        st.notes = [_subject(c.get("commit", {}).get("message", "")) for c in get("/commits?sha=main&per_page=15")]
    except Exception:  # noqa: BLE001 - the list is only for reading
        pass
    return st


# ---------------------------------------------------------------- downloads
def download(url: str, dest: Path, timeout: float = 60.0, progress: Callable | None = None) -> Path:
    """Save ``url`` to ``dest`` (written as ``dest.part`` first)."""
    from ._tls import ssl_context
    from .fileops import replace

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(_request(url), timeout=timeout, context=ssl_context()) as r, open(part, "wb") as f:  # noqa: S310 (fixed host)
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    replace(part, dest)
    return dest


def extract(archive: Path, dest: Path) -> Path:
    """Unpack GitHub's source zip into ``dest`` and return its one top folder; members that
    would land outside ``dest`` are refused."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target = (dest / name).resolve()
            if target != root and root not in target.parents:
                raise UpdateError(f"unsafe path in the source archive: {name}")
        z.extractall(dest)
    tops = [p for p in dest.iterdir() if p.is_dir()]
    if len(tops) != 1:
        raise UpdateError("unexpected layout of the source archive")
    return tops[0]


def wheel_asset(assets: dict) -> str:
    """The name of the release wheel that installs on this Python and platform, or ""."""
    try:
        from packaging.tags import sys_tags
        from packaging.utils import parse_wheel_filename
    except ImportError:
        return ""
    best, rank = "", None
    order = {str(t): i for i, t in enumerate(sys_tags())}
    for name in assets:
        if not name.endswith(".whl"):
            continue
        try:
            tags = parse_wheel_filename(name)[3]
        except Exception:  # noqa: BLE001
            continue
        r = min((order[str(t)] for t in tags if str(t) in order), default=None)
        if r is not None and (rank is None or r < rank):
            best, rank = name, r
    return best


def installer_asset(assets: dict) -> str:
    """The Windows setup.exe of a release (the CPU one when 0.2.0's -cpu/-gpu pair is there)."""
    names = [n for n in assets if n.lower().endswith("setup.exe")]
    names.sort(key=lambda n: "gpu" in n.lower())
    return names[0] if names else ""


# ---------------------------------------------------------------- the plan
@dataclass
class Step:
    """One preparing step, run while EWALD is open: a process (``command``, a list or a function
    returning one after the earlier steps ran) or a Python function ``call(plan)`` (run off the
    GUI thread)."""
    label: str
    command: list | Callable | None = None
    call: Callable | None = None
    cwd: str | None = None


def _uv() -> str | None:
    from .plugin_catalog import _uv

    return _uv()


def _install_env() -> dict:
    from .plugin_catalog import UV_TLS_ENV

    return dict(UV_TLS_ENV) if _uv() else {}


@dataclass
class Plan:
    """What :func:`plan` decided: preparing ``steps``, then (after EWALD closes) ``finish()``."""
    status: Status
    steps: list = field(default_factory=list)
    summary: str = ""
    blocked: str = ""            # why this install is not updated from here (and what to do)
    open_url: str = ""           # nothing runs: open this page to download the new version
    installer: str = ""          # frozen Windows app: setup.exe to start once EWALD has closed
    wheel_dir: str = ""
    source: str = ""             # editable: the checkout; built from source: the unpacked archive
    target_commit: str = ""
    rebuild: bool = False        # editable: pip install -e . after the fast-forward

    @property
    def install(self) -> Install:
        return self.status.install

    def finish(self) -> list[list[str]]:
        """The commands that replace files, run by the helper once EWALD has exited."""
        py, uv = sys.executable, _uv()
        if self.install.kind == "editable":
            cmds = [[_git() or "git", "-C", self.source, "merge", "--ff-only", self.target_commit]]
            if self.rebuild:
                cmds.append([uv, "pip", "install", "--python", py, "-e", self.source] if uv
                            else [py, "-m", "pip", "install", "-e", self.source])
            return cmds
        if self.installer:
            return []
        wheels = sorted(Path(self.wheel_dir).glob("ewald-*.whl"))
        if not wheels:
            raise UpdateError(f"no wheel was made in {self.wheel_dir}")
        whl = str(wheels[-1])
        if uv:
            return [[uv, "pip", "install", "--python", py, "--reinstall-package", "ewald", whl]]
        return [[py, "-m", "pip", "install", "--upgrade", "--force-reinstall", "--no-deps", whl],
                [py, "-m", "pip", "install", whl]]        # then any new dependency

    def state(self) -> dict | None:
        """What installed.json records after a wheel install (the commit pip cannot know)."""
        if self.install.kind == "editable" or self.installer:
            return None
        wheels = sorted(Path(self.wheel_dir).glob("ewald-*.whl"))
        return {"wheel": str(wheels[-1]) if wheels else "", "commit": self.target_commit,
                "channel": self.status.channel, "time": time.time()}


def _fresh(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def plan(status: Status) -> Plan:
    """How to bring this install to ``status.target``."""
    p = Plan(status)
    inst = status.install
    if not status.newer:
        p.blocked = "EWALD is up to date."
        return p
    if inst.kind == "unknown":
        p.blocked = "This EWALD was not installed with pip, so it cannot update itself."
        p.open_url = status.url
        return p
    if inst.kind == "frozen":
        exe = installer_asset(status.assets)
        if sys.platform == "win32" and inst.installer and exe:
            setup = update_dir() / "installer" / exe
            p.installer = str(setup)
            p.steps = [Step(f"Downloading {exe}", call=lambda plan: download(status.assets[exe], setup))]
            p.summary = f"Download {exe} and run it once EWALD has closed; the installer starts EWALD again."
        else:
            p.open_url = status.url
            p.summary = "Download the new version from the release page and replace this one."
        return p
    if inst.kind == "editable":
        return _plan_editable(p)
    ref = status.target
    root = update_dir()
    p.target_commit = status.target if status.channel == "main" else ""
    p.wheel_dir = str(root / "wheels" / re.sub(r"[^\w.-]", "_", ref))
    asset = wheel_asset(status.assets) if status.channel == "release" else ""
    if asset:
        p.steps = [Step(f"Downloading {asset}",
                        call=lambda plan: download(status.assets[asset], _fresh(Path(plan.wheel_dir)) / asset))]
        p.summary = f"Install the release wheel {asset}."
        return p

    def fetch_source(plan):
        archive = download(f"https://codeload.github.com/{REPO}/zip/{ref}", root / "source.zip")
        plan.source = str(extract(archive, root / "source"))
        _fresh(Path(plan.wheel_dir))

    def build():
        uv = _uv()
        if uv:
            return [uv, "build", "--wheel", "--python", sys.executable, "--out-dir", p.wheel_dir, p.source]
        return [sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", p.wheel_dir, p.source]

    p.steps = [Step(f"Downloading the source of {ref[:12]}", call=fetch_source),
               Step("Building the wheel (the C++ part takes a minute or more)", command=build)]
    p.summary = f"Build EWALD {ref[:12]} from source and install it."
    return p


def _plan_editable(p: Plan) -> Plan:
    inst = p.install
    if not inst.path or not inst.commit:
        p.blocked = "This is an editable install outside a git checkout: update it by hand."
        return p
    if inst.branch != "main":
        p.blocked = (f"The checkout in {inst.path} is on branch {inst.branch!r}, not main: switch to "
                     "main, or pull and reinstall by hand.")
        return p
    if p.status.message and "also has commits" in p.status.message:
        p.blocked = (f"The checkout in {inst.path} has commits that are not on main, so it cannot "
                     "fast-forward: merge or rebase by hand.")
        return p
    p.source = inst.path

    def inspect(plan):
        sha = _run_git(plan.source, "rev-parse", "FETCH_HEAD")
        try:
            _run_git(plan.source, "merge-base", "--is-ancestor", "HEAD", sha)
        except UpdateError:
            raise UpdateError("the checkout has commits that are not on main: merge or rebase by hand") from None
        changed = _run_git(plan.source, "diff", "--name-only", "HEAD", sha).splitlines()
        dirty = {line[3:].strip() for line in _run_git(plan.source, "status", "--porcelain", "--untracked-files=no").splitlines()}
        clash = sorted(dirty & set(changed))
        if clash:
            raise UpdateError("local changes to files the update changes; commit or stash them first: " + ", ".join(clash[:8]))
        plan.target_commit = sha
        plan.rebuild = any(f.startswith(REBUILD_PATHS) for f in changed)

    p.steps = [Step("Fetching main from GitHub", command=[_git() or "git", "-C", inst.path, "fetch", f"{PAGE}.git", "main"]),
               Step("Checking what changed", call=inspect)]
    p.summary = (f"git pull main into {inst.path}; pip install -e . again only when the C++ part or "
                 "the package metadata changed.")
    return p


# ---------------------------------------------------------------- the helper
def _launcher_pid() -> int | None:
    """On Windows a console script (``ewald.exe``) is a launcher that waits for this Python;
    pip replaces that exe, so the helper waits for it too."""
    if sys.platform != "win32":
        return None
    stem = Path(sys.argv[0] or "").name.lower().rsplit(".", 1)[0]
    return os.getppid() if stem in ("ewald", "ewald-gui") else None


def helper_command(p: Plan, relaunch: list | None, echo: bool = False) -> list[str]:
    """Write the helper's job and return the command that starts it (from a copy of
    :mod:`ewald.update_helper` in the update folder, so the package can be replaced)."""
    from . import update_helper
    from .fileops import write_text

    root = update_dir()
    root.mkdir(parents=True, exist_ok=True)
    pids = [os.getpid()] + ([pid] if (pid := _launcher_pid()) else [])
    job = {"pids": pids, "commands": p.finish(), "env": _install_env(), "relaunch": relaunch or [],
           "log": str(root / "update.log"), "result": str(root / "result.json"),
           "state": p.state(), "state_path": str(_state_path()), "echo": echo,
           "from": p.install.commit or p.install.version, "to": p.target_commit or p.status.target}
    write_text(root / "job.json", json.dumps(job, indent=1))
    script = root / "update_helper.py"
    shutil.copyfile(update_helper.__file__, script)
    return [sys.executable, "-I", str(script), str(root / "job.json")]


def take_result() -> dict | None:
    """The helper's result of the last update (once: the file is removed), or None."""
    path = update_dir() / "result.json"
    if not path.exists():
        return None
    data = _read_json(path)
    try:
        path.unlink()
    except OSError:
        pass
    return data or None


# ---------------------------------------------------------------- daily check
def due(interval: float = 86400.0) -> bool:
    """Whether the opt-in background check (``general.check_updates``) should run now."""
    return time.time() - _read_json(update_dir() / "last_check.json").get("time", 0) >= interval


def mark_checked(status: Status | None = None):
    from .fileops import write_text

    update_dir().mkdir(parents=True, exist_ok=True)
    write_text(update_dir() / "last_check.json",
               json.dumps({"time": time.time(), "target": status.target if status else ""}))


# ---------------------------------------------------------------- CLI
def run_steps(p: Plan, say=print):
    """Run the preparing steps in this process (``ewald update``)."""
    for step in p.steps:
        say(f"- {step.label}")
        if step.call:
            step.call(p)
            continue
        cmd = step.command() if callable(step.command) else step.command
        if cmd and subprocess.run(cmd, cwd=step.cwd, env={**os.environ, **_install_env()}).returncode:
            raise UpdateError(f"{step.label} failed: {' '.join(cmd)}")


def cli(check_only: bool = False, channel: str | None = None, yes: bool = False) -> int:
    """``ewald update``: print the status; update unless ``check_only``."""
    try:
        status = check(channel=channel)
    except UpdateError as e:
        print(e, file=sys.stderr)
        return 1
    print(status.install.describe())
    print(status.describe())
    for line in status.notes[:15]:
        print("   ", line)
    if check_only or not status.newer:
        return 0
    p = plan(status)
    if p.blocked:
        print(p.blocked)
        return 1
    if p.open_url:
        print(f"{p.summary}\n{p.open_url}")
        return 0
    print(p.summary)
    if not yes and input("Update now? [y/N] ").strip().lower() not in ("y", "yes"):
        return 1
    try:
        run_steps(p)
        if p.installer:
            subprocess.Popen([p.installer])   # noqa: S603 - the release's setup.exe, downloaded just now
            print("The installer takes over from here.")
            return 0
        cmd = helper_command(p, None, echo=True)
    except (UpdateError, OSError) as e:
        print(f"Update failed: {e}", file=sys.stderr)
        return 1
    subprocess.Popen(cmd)   # noqa: S603 - waits for this process, then replaces the files
    print(f"Finishing once this command has exited (log: {update_dir() / 'update.log'}).")
    return 0

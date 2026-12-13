"""Updating from GitHub (ewald.updates, ewald.update_helper): install kinds, the check against
GitHub (faked), plans per kind and platform, and the helper that finishes after EWALD exits."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from ewald import update_helper, updates as u


@pytest.fixture(autouse=True)
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("EWALD_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(u, "_uv", lambda: None)
    return tmp_path / "config"


def git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True,
                          encoding="utf-8").stdout.strip()


# ---------------------------------------------------------------- what is installed
@pytest.mark.parametrize("url, windows, path", [
    ("file:///C:/Users/kim/ewald", True, r"C:\Users\kim\ewald"),
    ("file:///C:/Users/kim/my%20ewald", True, r"C:\Users\kim\my ewald"),
    ("file://server/share/ewald", True, r"\\server\share\ewald"),
    ("file:///home/kim/ewald", False, "/home/kim/ewald"),
])
def test_file_urls_from_pip_on_every_platform(url, windows, path):
    assert u.file_url_path(url, windows=windows) == path


class FakeDist:
    def __init__(self, direct_url, version="0.2.0"):
        self.direct_url, self.version = direct_url, version

    def read_text(self, name):
        return json.dumps(self.direct_url) if name == "direct_url.json" and self.direct_url is not None else None


def fake_dist(monkeypatch, direct_url):
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: FakeDist(direct_url))


def test_editable_git_checkout_is_found(tmp_path, monkeypatch):
    repo = tmp_path / "ewald"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "first")
    fake_dist(monkeypatch, {"url": repo.as_uri(), "dir_info": {"editable": True}})
    inst = u.current()
    assert (inst.kind, inst.branch, inst.commit) == ("editable", "main", git(repo, "rev-parse", "HEAD"))
    assert u.resolve_channel(inst) == "main"


def test_pip_installs_from_git_and_wheels(monkeypatch, tmp_path):
    fake_dist(monkeypatch, {"url": "https://github.com/frssp/ewald",
                            "vcs_info": {"vcs": "git", "commit_id": "a" * 40, "requested_revision": "v0.2.0"}})
    inst = u.current()
    assert (inst.kind, inst.commit, u.resolve_channel(inst)) == ("git", "a" * 40, "release")
    assert u.resolve_channel(u.Install("git", "0.2.0", "a" * 40, branch="main")) == "main"
    assert u.resolve_channel(inst, "main") == "main"            # the setting wins
    whl = tmp_path / "ewald-0.2.0-cp312-cp312-win_amd64.whl"
    fake_dist(monkeypatch, {"url": whl.as_uri(), "archive_info": {}})
    assert (u.current().kind, u.current().commit) == ("wheel", "")
    assert u.resolve_channel(u.current()) == "release"
    # a wheel this updater installed from main remembers its commit and channel
    u.update_dir().mkdir(parents=True)
    u._state_path().write_text(json.dumps({"wheel": str(whl), "commit": "b" * 40, "channel": "main"}), encoding="utf-8")
    inst = u.current()
    assert (inst.commit, u.resolve_channel(inst)) == ("b" * 40, "main")


def test_frozen_app_follows_releases(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "ewald-gui.exe"))
    monkeypatch.setattr(sys, "platform", "win32")
    (tmp_path / "unins000.exe").write_bytes(b"")
    inst = u.current()
    assert (inst.kind, inst.installer) == ("frozen", True)
    assert u.resolve_channel(inst, "main") == "release"


# ---------------------------------------------------------------- the check (GitHub faked)
def github(pages):
    calls = []

    def get(path):
        calls.append(path)
        if path not in pages:
            raise OSError(f"404 {path}")
        return pages[path]
    get.calls = calls
    return get


def commit(sha, message):
    return {"sha": sha, "commit": {"message": message, "committer": {"date": "2026-12-13T10:00:00Z"}}}


MAIN = commit("c" * 40, "newest")


def test_main_counts_the_commits_behind_newest_first():
    get = github({"/commits/main": MAIN, f"/compare/{'a' * 40}...{'c' * 40}": {
        "status": "ahead", "ahead_by": 2, "html_url": "https://github.com/x/compare",
        "commits": [commit("b" * 40, "older\n\nbody"), commit("c" * 40, "newest")]}})
    st = u.check(u.Install("git", "0.2.0", "a" * 40, branch="main"), channel="auto", get=get)
    assert (st.newer, st.behind, st.notes) == (True, 2, ["newest", "older"])
    assert "2 commits newer" in st.describe()


def test_main_up_to_date_and_ahead():
    st = u.check(u.Install("editable", "0.2.0", "c" * 40, "/x", "main"), channel="main",
                 get=github({"/commits/main": MAIN}))
    assert not st.newer and st.describe().startswith("Up to date")
    get = github({"/commits/main": MAIN, f"/compare/{'d' * 40}...{'c' * 40}": {"status": "behind", "ahead_by": 0}})
    st = u.check(u.Install("editable", "0.2.0", "d" * 40, "/x", "main"), channel="main", get=get)
    assert not st.newer and "commits that main does not have" in st.message


def test_unknown_or_local_commit_still_offers_main():
    get = github({"/commits/main": MAIN, "/commits?sha=main&per_page=15": [MAIN]})
    st = u.check(u.Install("wheel", "0.2.0"), channel="main", get=get)
    assert st.newer and st.behind is None and st.notes == ["newest"]
    st = u.check(u.Install("git", "0.2.0", "e" * 40, branch="main"), channel="main", get=get)   # compare 404
    assert st.newer


def test_release_compares_versions():
    rel = {"tag_name": "v0.3.0", "published_at": "2026-12-20T00:00:00Z", "html_url": "https://github.com/r",
           "body": "### Added\n\n- things", "assets": [{"name": "a.whl", "browser_download_url": "https://x/a.whl"}]}
    st = u.check(u.Install("wheel", "0.2.0"), channel="release", get=github({"/releases/latest": rel}))
    assert st.newer and st.target == "v0.3.0" and st.notes == ["### Added", "- things"]
    assert st.assets == {"a.whl": "https://x/a.whl"}
    st = u.check(u.Install("wheel", "0.3.0"), channel="release", get=github({"/releases/latest": rel}))
    assert not st.newer


def test_github_errors_are_update_errors():
    with pytest.raises(u.UpdateError, match="could not read main"):
        u.check(u.Install("wheel", "0.2.0"), channel="main", get=github({}))


# ---------------------------------------------------------------- plans
def status(inst, channel="main", **kw):
    return u.Status(inst, channel, kw.pop("target", "c" * 40), newer=True, **kw)


def test_up_to_date_and_unknown_installs_are_not_planned():
    assert u.plan(u.Status(u.Install("wheel", "0.2.0"), "main")).blocked == "EWALD is up to date."
    p = u.plan(status(u.Install("unknown", "0.2.0"), url="https://github.com/x"))
    assert p.blocked and p.open_url


def test_editable_on_another_branch_is_left_alone():
    p = u.plan(status(u.Install("editable", "0.2.0", "a" * 40, "/src/ewald", "feature")))
    assert "branch 'feature'" in p.blocked and not p.steps


def test_wheel_from_main_is_built_from_the_source_archive():
    p = u.plan(status(u.Install("wheel", "0.2.0")))
    assert [s.call is not None for s in p.steps] == [True, False]
    p.source = "/tmp/src"
    cmd = p.steps[1].command()
    assert cmd[:4] == [sys.executable, "-m", "pip", "wheel"] and "--no-deps" in cmd


def test_wheel_build_with_uv(monkeypatch):
    monkeypatch.setattr(u, "_uv", lambda: "/usr/bin/uv")
    p = u.plan(status(u.Install("wheel", "0.2.0")))
    p.source = "/tmp/src"
    assert p.steps[1].command()[:3] == ["/usr/bin/uv", "build", "--wheel"]


def test_release_wheel_that_fits_is_downloaded():
    from packaging.tags import sys_tags

    tag = next(iter(sys_tags()))
    fits = f"ewald-0.3.0-{tag.interpreter}-{tag.abi}-{tag.platform}.whl"
    assets = {"ewald-0.3.0-cp39-cp39-win32.whl": "x", fits: "https://x/" + fits, "ewald-0.3.0.tar.gz": "y"}
    assert u.wheel_asset(assets) == fits
    p = u.plan(status(u.Install("wheel", "0.2.0"), "release", target="v0.3.0", assets=assets))
    assert len(p.steps) == 1 and fits in p.steps[0].label


def test_finish_installs_the_wheel_with_pip_or_uv(tmp_path, monkeypatch):
    p = u.plan(status(u.Install("git", "0.2.0", "a" * 40, branch="main")))
    with pytest.raises(u.UpdateError, match="no wheel"):
        p.finish()
    Path(p.wheel_dir).mkdir(parents=True)
    whl = Path(p.wheel_dir) / "ewald-0.2.0-cp312-cp312-win_amd64.whl"
    whl.write_bytes(b"")
    first, second = p.finish()
    assert "--force-reinstall" in first and "--no-deps" in first and second[-1] == str(whl)
    assert p.state()["commit"] == "c" * 40 and p.state()["channel"] == "main"
    monkeypatch.setattr(u, "_uv", lambda: "uv")
    assert p.finish() == [["uv", "pip", "install", "--python", sys.executable, "--reinstall-package", "ewald", str(whl)]]


@pytest.mark.parametrize("platform, installer, expect", [
    ("win32", True, "installer"), ("win32", False, "page"), ("darwin", False, "page"), ("linux", False, "page")])
def test_frozen_app_runs_the_installer_on_windows_only(monkeypatch, platform, installer, expect):
    monkeypatch.setattr(sys, "platform", platform)
    assets = {"ewald-0.2.0-win64-gpu-setup.exe": "g", "ewald-0.2.0-win64-cpu-setup.exe": "c", "ewald-0.2.0.tar.gz": "s"}
    p = u.plan(status(u.Install("frozen", "0.1.0", installer=installer), "release", target="v0.2.0",
                      assets=assets, url="https://github.com/r"))
    if expect == "installer":
        assert p.installer.endswith("ewald-0.2.0-win64-cpu-setup.exe") and len(p.steps) == 1
        assert p.finish() == [] and p.state() is None
    else:
        assert p.open_url == "https://github.com/r" and not p.steps


def test_wheel_names_from_a_windows_machine():
    assert u.installer_asset({"ewald-0.3.0-win64-setup.exe": "x", "ewald-0.3.0-win64-portable.zip": "y"}) == "ewald-0.3.0-win64-setup.exe"


def test_source_archive_with_unsafe_paths_is_refused(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("ewald-x/setup.py", "")
        z.writestr("../escape.py", "")
    with pytest.raises(u.UpdateError, match="unsafe"):
        u.extract(bad, tmp_path / "out")
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("ewald-abc/setup.py", "")
    assert u.extract(good, tmp_path / "out").name == "ewald-abc"


# ---------------------------------------------------------------- editable, end to end (local git)
@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """An 'origin' with two commits and a checkout at the first, with PAGE pointing at origin."""
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "main")
    for args in (("config", "user.name", "t"), ("config", "user.email", "t@t")):
        git(origin, *args)
    (origin / "a.py").write_text("x = 1\n", encoding="utf-8")
    git(origin, "add", ".")
    git(origin, "commit", "-q", "-m", "first")
    work = tmp_path / "work"
    subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True)
    for args in (("config", "user.name", "t"), ("config", "user.email", "t@t")):
        git(work, *args)
    monkeypatch.setattr(u, "PAGE", str(origin).removesuffix(".git"))
    return origin, work


def new_commit(origin, name, text="y = 2\n"):
    path = origin / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    git(origin, "add", ".")
    git(origin, "commit", "-q", "-m", f"change {name}")
    return git(origin, "rev-parse", "HEAD")


def editable_plan(origin, work):
    sha = git(origin, "rev-parse", "HEAD")
    inst = u.Install("editable", "0.2.0", git(work, "rev-parse", "HEAD"), str(work), "main")
    p = u.plan(status(inst, target=sha))
    # PAGE + ".git": the fixture's origin is a plain folder, so fetch it directly
    p.steps[0].command[-2] = str(origin)
    return p


def run_helper(p, tmp_path, relaunch=None):
    cmd = u.helper_command(p, relaunch)
    job = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
    done = subprocess.run([sys.executable, "-c", "pass"])         # a process that has exited
    job.update(pids=[], retry_delay=0)
    assert done.returncode == 0
    Path(cmd[-1]).write_text(json.dumps(job), encoding="utf-8")
    assert Path(cmd[2]).read_text(encoding="utf-8") == Path(update_helper.__file__).read_text(encoding="utf-8")
    return subprocess.run(cmd, capture_output=True, encoding="utf-8", timeout=60)


def test_editable_checkout_fast_forwards_after_exit(checkout, tmp_path):
    origin, work = checkout
    new_commit(origin, "b.py")
    p = editable_plan(origin, work)
    u.run_steps(p, say=lambda *_: None)
    assert not p.rebuild
    assert p.finish() == [[u._git(), "-C", str(work), "merge", "--ff-only", git(origin, "rev-parse", "HEAD")]]
    assert not (work / "b.py").exists()                          # nothing changed while EWALD runs
    marker = tmp_path / "started"
    out = run_helper(p, tmp_path, [sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"])
    assert out.returncode == 0, out.stdout + out.stderr
    assert git(work, "rev-parse", "HEAD") == git(origin, "rev-parse", "HEAD")
    for _ in range(50):
        if marker.exists():
            break
        __import__("time").sleep(0.1)
    assert marker.exists()                                       # EWALD started again
    result = u.take_result()
    assert result["ok"] and result["to"] == git(origin, "rev-parse", "HEAD")
    assert u.take_result() is None                               # reported once


def test_editable_rebuilds_when_the_cpp_part_changes(checkout):
    origin, work = checkout
    new_commit(origin, "src/ewald/_csrc/cna.cpp", "int x;\n")
    p = editable_plan(origin, work)
    u.run_steps(p, say=lambda *_: None)
    assert p.rebuild and p.finish()[-1] == [sys.executable, "-m", "pip", "install", "-e", str(work)]


def test_editable_with_clashing_local_changes_stops_before_closing(checkout):
    origin, work = checkout
    new_commit(origin, "a.py", "x = 3\n")
    (work / "a.py").write_text("x = 'mine'\n", encoding="utf-8")
    p = editable_plan(origin, work)
    with pytest.raises(u.UpdateError, match="local changes.*a.py"):
        u.run_steps(p, say=lambda *_: None)


def test_helper_reports_a_failed_command(tmp_path):
    p = u.Plan(status(u.Install("wheel", "0.2.0")), wheel_dir=str(tmp_path / "w"))
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "ewald-0.2.0-py3-none-any.whl").write_bytes(b"")
    p.finish = lambda: [[sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"]]
    out = run_helper(p, tmp_path)
    assert out.returncode == 1
    result = u.take_result()
    assert not result["ok"] and "boom" in Path(result["log"]).read_text(encoding="utf-8")
    assert not u._state_path().exists()                          # a failed install records nothing


def test_helper_waits_for_ewald_to_exit():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
    assert update_helper.alive(proc.pid)
    assert update_helper.wait_for([proc.pid], seconds=0.1) is False
    proc.wait()
    assert update_helper.wait_for([proc.pid], seconds=5)


def test_daily_check_is_due_once_a_day():
    assert u.due()
    u.mark_checked()
    assert not u.due() and u.due(interval=0)


def test_cli_check(monkeypatch, capsys):
    from ewald.__main__ import main

    st = status(u.Install("wheel", "0.2.0"), notes=["newest"], date="2026-12-13")
    monkeypatch.setattr(u, "check", lambda channel=None: st)
    assert main(["update", "--check"]) in (0, None)
    out = capsys.readouterr().out
    assert "Update available" in out and "newest" in out

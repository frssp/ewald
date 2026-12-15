"""ewald:// links (ewald.deeplink): what a web page may ask EWALD to open, and the OS registration."""
import pytest

from ewald import deeplink
from ewald.deeplink import DeepLink, DeepLinkError

SCHEMES = ("fakeloc", "aiida")


def test_parse_reads_location_and_title():
    link = deeplink.parse("ewald://open?location=fakeloc%3A1234%2Fscf&title=PK%201234%20%C2%B7%20Si", SCHEMES)
    assert link == DeepLink("fakeloc:1234/scf", "PK 1234 · Si")
    assert deeplink.parse(link.url(), SCHEMES) == link        # url() round-trips


@pytest.mark.parametrize("url", [
    "ewald:open?location=fakeloc:7",            # some browsers drop the //
    "ewald://open/?location=fakeloc:7",         # Chrome on Windows may add a /
    " EWALD://OPEN?location=fakeloc:7 ",        # scheme and action ignore case, blanks are trimmed
    "ewald://open?location=FakeLoc:7",
])
def test_parse_accepts_browser_variants(url):
    assert deeplink.parse(url, SCHEMES).location.lower() == "fakeloc:7"


@pytest.mark.parametrize("url, why", [
    ("ewald://open?location=/etc/passwd", "installed reader"),             # local paths: never
    ("ewald://open?location=C%3A%5Cdata%5Cx.ewd", "installed reader"),     # a Windows drive is not a scheme
    ("ewald://open?location=host%3A%2Fhome%2Fu%2Fx", "installed reader"),  # SSH host:/path
    ("ewald://open?location=ssh%3A%2F%2Fevil%2Fx", "installed reader"),
    ("ewald://open?location=notebook.py", "installed reader"),
    ("ewald://run?location=fakeloc:1", "Unknown link action"),
    ("ewald://open?location=fakeloc:1&location=fakeloc:2", "exactly one"),
    ("ewald://open?title=x", "exactly one"),
    ("ewald://open?location=fakeloc:1&code=print(1)", "Unknown link field"),
    ("ewald://open?location=fakeloc%3A1%0A2", "control characters"),
    ("ewald://open?location=fakeloc:" + "1" * 3000, "longer than"),
    ("https://example.org/?location=fakeloc:1", "Not an ewald"),
])
def test_parse_refuses(url, why):
    with pytest.raises(DeepLinkError, match=why):
        deeplink.parse(url, SCHEMES)


def test_title_is_plain_short_text():
    link = deeplink.parse("ewald://open?location=fakeloc:1&title=" + "a%09b%1B" + "x" * 500, SCHEMES)
    assert link.title.startswith("a b") and "\x1b" not in link.title
    assert len(link.title) == deeplink.MAX_TITLE


def test_default_schemes_are_the_installed_readers(monkeypatch):
    from ewald import plugins

    plugins.register_reader("fake-scheme", lambda p, **k: [], schemes=("fakeloc",), priority=None)
    try:
        assert "fakeloc" in deeplink.location_schemes()
        assert deeplink.parse("ewald://open?location=fakeloc:1").location == "fakeloc:1"
    finally:
        plugins._registry.readers.pop("fake-scheme", None)
    with pytest.raises(DeepLinkError):
        deeplink.parse("ewald://open?location=fakeloc:1")


def test_is_deep_link():
    assert deeplink.is_deep_link("ewald://open?location=x:1") and deeplink.is_deep_link("EWALD:open")
    assert not deeplink.is_deep_link("ewald.py") and not deeplink.is_deep_link(None)


def test_desktop_entry_quotes_the_command():
    text = deeplink.desktop_entry(["/opt/my apps/ewald-gui"])
    assert 'Exec="/opt/my apps/ewald-gui" %u' in text
    assert "MimeType=x-scheme-handler/ewald;" in text and "NoDisplay=true" in text


def test_register_and_unregister_on_linux(tmp_path, monkeypatch):
    monkeypatch.setattr(deeplink.sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    calls = []
    monkeypatch.setattr(deeplink, "_run_quietly", lambda args: calls.append(args) or True)
    message = deeplink.register()
    entry = tmp_path / "applications" / deeplink.DESKTOP_FILE
    assert str(entry) in message and "x-scheme-handler/ewald" in entry.read_text(encoding="utf-8")
    assert b"\r\n" not in entry.read_bytes()
    assert ["xdg-mime", "default", deeplink.DESKTOP_FILE, "x-scheme-handler/ewald"] in calls
    assert "Removed" in deeplink.unregister() and not entry.exists()
    assert "No ewald" in deeplink.unregister()


def test_register_on_macos_points_to_the_app(monkeypatch):
    monkeypatch.setattr(deeplink.sys, "platform", "darwin")
    with pytest.raises(DeepLinkError, match="EWALD.app"):
        deeplink.register()


def test_cli_register_links(tmp_path, monkeypatch, capsys):
    from ewald.__main__ import main

    monkeypatch.setattr(deeplink.sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(deeplink, "_run_quietly", lambda args: True)
    main(["register-links"])
    assert (tmp_path / "applications" / deeplink.DESKTOP_FILE).exists()
    main(["register-links", "--remove"])
    assert not (tmp_path / "applications" / deeplink.DESKTOP_FILE).exists()
    assert "Registered" in capsys.readouterr().out


# ensure_registered: the GUI's start-up registration (tests/conftest.py replaces it in every
# other test so no window registers links for the developer's account; this is the real one)
from ewald.deeplink import ensure_registered as real_ensure_registered


@pytest.fixture
def linux_home(tmp_path, monkeypatch):
    monkeypatch.setattr(deeplink.sys, "platform", "linux")
    monkeypatch.setattr(deeplink.sys, "frozen", False, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_DIRS", str(tmp_path / "system"))
    monkeypatch.setattr(deeplink, "_run_quietly", lambda args: True)
    return tmp_path


def _entry(folder, exec_line, name=deeplink.DESKTOP_FILE):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(f"[Desktop Entry]\nType=Application\nExec={exec_line}\n",
                               encoding="utf-8", newline="\n")


def test_ensure_registered_registers_when_nothing_handles_links(linux_home, monkeypatch):
    monkeypatch.setattr(deeplink, "_output", lambda args: None)          # no xdg-mime
    message = real_ensure_registered()
    entry = linux_home / "home" / "applications" / deeplink.DESKTOP_FILE
    assert message and "Registered" in message and entry.is_file()
    assert real_ensure_registered() is None        # the second start finds its own entry alive


def test_ensure_registered_leaves_a_working_handler_alone(linux_home, monkeypatch):
    program = linux_home / "installer" / "ewald-gui"
    program.parent.mkdir()
    program.write_text("", encoding="utf-8")
    _entry(linux_home / "system" / "applications", f'"{program}" %u', name="ewald-app.desktop")
    monkeypatch.setattr(deeplink, "_output", lambda args: "ewald-app.desktop\n")
    monkeypatch.setattr(deeplink, "register", lambda: pytest.fail("took over a working handler"))
    assert deeplink.handler_program(deeplink.registered_handler()) == str(program)
    assert real_ensure_registered() is None


def test_ensure_registered_replaces_a_handler_whose_program_is_gone(linux_home, monkeypatch):
    _entry(linux_home / "home" / "applications", '"/old venv/bin/ewald-gui" %u')   # a deleted venv
    monkeypatch.setattr(deeplink, "_output", lambda args: deeplink.DESKTOP_FILE)
    assert "Registered" in real_ensure_registered()
    text = (linux_home / "home" / "applications" / deeplink.DESKTOP_FILE).read_text(encoding="utf-8")
    assert "/old venv/" not in text


def test_ensure_registered_on_windows_reads_the_registered_command(monkeypatch):
    monkeypatch.setattr(deeplink.sys, "platform", "win32")
    monkeypatch.setattr(deeplink.sys, "frozen", False, raising=False)
    done = []
    monkeypatch.setattr(deeplink, "register", lambda: done.append(1) or "Registered")
    monkeypatch.setattr(deeplink, "_windows_handler", lambda: r'"C:\gone\python\pythonw.exe" -m ewald gui "%1"')
    monkeypatch.setattr(deeplink, "_alive", lambda program: program == r"C:\Program Files\EWALD\ewald-gui.exe")
    assert real_ensure_registered() == "Registered" and done == [1]      # the installer was removed
    monkeypatch.setattr(deeplink, "_windows_handler", lambda: r'"C:\Program Files\EWALD\ewald-gui.exe" "%1"')
    assert real_ensure_registered() is None and done == [1]             # a working install keeps the links
    monkeypatch.setattr(deeplink, "_windows_handler", lambda: None)
    assert real_ensure_registered() == "Registered" and done == [1, 1]


@pytest.mark.parametrize("platform, command, program", [
    ("win32", r'"C:\Program Files\EWALD\ewald-gui.exe" "%1"', r"C:\Program Files\EWALD\ewald-gui.exe"),
    ("win32", r'C:\Python312\Scripts\ewald-gui.exe "%1"', r"C:\Python312\Scripts\ewald-gui.exe"),
    ("linux", '"/opt/my apps/ewald-gui" %u', "/opt/my apps/ewald-gui"),
    ("linux", "ewald-gui %u", "ewald-gui"),
    ("linux", "", None),
    ("linux", '"unterminated %u', None),
])
def test_handler_program(monkeypatch, platform, command, program):
    monkeypatch.setattr(deeplink.sys, "platform", platform)
    assert deeplink.handler_program(command) == program


@pytest.mark.parametrize("platform, frozen", [("darwin", False), ("win32", True)])
def test_ensure_registered_skips_macos_and_frozen_apps(monkeypatch, platform, frozen):
    monkeypatch.setattr(deeplink.sys, "platform", platform)
    monkeypatch.setattr(deeplink.sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(deeplink, "register", lambda: pytest.fail("registered"))
    monkeypatch.setattr(deeplink, "registered_handler", lambda: None)
    assert real_ensure_registered() is None


def test_ensure_registered_never_raises(linux_home, monkeypatch):
    monkeypatch.setattr(deeplink, "registered_handler", lambda: None)

    def broken():
        raise PermissionError("read-only home")

    monkeypatch.setattr(deeplink, "register", broken)
    assert real_ensure_registered() is None

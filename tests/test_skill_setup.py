"""ewald's agent skill (src/ewald/skills/ewald/SKILL.md) and ``ewald setup``, which copies it where
Claude Code, Codex and Pi read skills."""
import ntpath
import re

import pytest

from ewald.__main__ import main
from ewald.skill_setup import AGENT_DIRS, install, skill_files, target_dir


def _front_matter(text):
    head = text.split("---", 2)[1]
    name = re.search(r"^name:\s*(\S+)", head, re.M).group(1)
    desc = re.search(r"^description:\s*>-\n((?:  .*\n)+)", head, re.M).group(1)
    return name, " ".join(line.strip() for line in desc.splitlines())


def test_the_skill_follows_the_agent_skills_format():
    files = skill_files()
    assert "SKILL.md" in files
    text = files["SKILL.md"]
    name, desc = _front_matter(text)
    assert name == "ewald" and 50 < len(desc) <= 1024 and "<" not in desc
    assert text.startswith("---\n") and "\r" not in text
    for section in ("## Scope the request first", "## Check the installed version", "## Reuse first",
                    "## Common mistakes", "## Report the result", "Not executed"):
        assert section in text


def test_the_skill_names_only_what_exists():
    """Every name the skill imports or calls is in this version of ewald."""
    import ewald
    from ewald import modifiers
    from ewald.__main__ import main as _  # noqa: F401  (the commands below are its subcommands)

    text = skill_files()["SKILL.md"]
    for line in re.findall(r"^from ewald import (.+)$", text, re.M):
        for name in (n.strip() for n in line.split("#")[0].split(",")):
            assert hasattr(ewald, name), name
    for name in ("CoordinationAnalysis",):
        assert hasattr(modifiers, name)
    for cmd in re.findall(r"`ewald (\w+)", text):
        with pytest.raises(SystemExit) as exc:
            main([cmd, "--help"])
        assert exc.value.code == 0, cmd
    assert hasattr(ewald, "sensitivity") and "time_per_frame" in str(__import__("inspect").signature(ewald.msd))


def test_install_into_a_project_and_keep_edits(tmp_path):
    done = install(["claude", "codex", "pi"], project=tmp_path)
    assert [what for _, what in done] == ["installed", "installed"]        # codex and pi share .agents/skills
    skill = tmp_path / ".claude" / "skills" / "ewald" / "SKILL.md"
    assert skill.read_text(encoding="utf-8") == skill_files()["SKILL.md"]
    assert (tmp_path / ".agents" / "skills" / "ewald" / "SKILL.md").is_file()
    assert install(["claude"], project=tmp_path)[0][1] == "up to date"
    skill.write_text(skill.read_text(encoding="utf-8") + "\nmy note\n", encoding="utf-8")
    assert install(["claude"], project=tmp_path)[0][1].startswith("kept")
    assert "my note" in skill.read_text(encoding="utf-8")
    assert install(["claude"], project=tmp_path, force=True)[0][1] == "updated"
    assert b"\r\n" not in skill.read_bytes()


def test_global_install_goes_to_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    assert target_dir("claude", global_=True) == tmp_path / ".claude" / "skills" / "ewald"
    assert target_dir("codex", global_=True) == tmp_path / ".agents" / "skills" / "ewald"
    with pytest.raises(ValueError):
        target_dir("cursor")


def test_target_folders_are_built_from_parts_on_windows_too():
    """The agent folders are path parts, never '/'-joined strings, so Windows gets backslashes."""
    for parts in AGENT_DIRS.values():
        assert all("/" not in p and "\\" not in p for p in parts)
    assert ntpath.join("C:\\proj", *AGENT_DIRS["claude"], "ewald") == "C:\\proj\\.claude\\skills\\ewald"


def test_cli(tmp_path, capsys):
    assert main(["setup", "all", "--project", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "installed" in out and "ewald mcp" in out
    assert main(["setup", "--project", str(tmp_path)]) == 0
    assert "up to date" in capsys.readouterr().out

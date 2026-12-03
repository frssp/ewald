"""Install ewald's agent skill for coding agents (``ewald setup``).

The skill (``ewald/skills/ewald/SKILL.md``, in the Agent Skills format that Claude Code, Codex, Pi
and other coding agents read) tells an agent outside ewald how to scope an analysis request, where
the API reference is (``ewald api``), which mistakes are common and how to report results. It
ships with the package so its advice matches the installed version; ``ewald setup`` copies it into
the folder the agent reads skills from: the project's (default) or the user's (``--global``).
"""
from __future__ import annotations

from importlib import resources
from pathlib import Path, PurePosixPath

#: Where each coding agent reads skills from, relative to the project or the home folder.
AGENT_DIRS = {"claude": (".claude", "skills"), "codex": (".agents", "skills"), "pi": (".agents", "skills")}
SKILL_NAME = "ewald"


def skill_files() -> dict[str, str]:
    """The files of the shipped skill: {relative path (with '/'): text}."""
    root = resources.files("ewald").joinpath("skills", SKILL_NAME)
    out = {}

    def walk(node, prefix):
        for child in sorted(node.iterdir(), key=lambda c: c.name):
            if child.is_dir():
                walk(child, prefix + (child.name,))
            elif child.name.endswith(".md"):
                out[str(PurePosixPath(*prefix, child.name))] = child.read_text(encoding="utf-8")

    walk(root, ())
    return out


def target_dir(agent: str, global_: bool = False, project: str | Path | None = None) -> Path:
    """The folder the skill goes into for ``agent`` ("claude", "codex" or "pi")."""
    if agent not in AGENT_DIRS:
        raise ValueError(f"unknown agent {agent!r}; one of {', '.join(AGENT_DIRS)}")
    base = Path.home() if global_ else Path(project or Path.cwd())
    return base.joinpath(*AGENT_DIRS[agent], SKILL_NAME)


def install(agents=("claude",), global_: bool = False, project: str | Path | None = None,
            force: bool = False) -> list[tuple[Path, str]]:
    """Copy the skill for each of ``agents``; returns ``[(folder, what happened)]``, where what
    happened is "installed", "updated", "up to date" or "kept: ..." (a copy that differs from this
    version's, which may hold the user's edits, is replaced only with ``force``)."""
    files = skill_files()
    done, seen = [], set()
    for agent in agents:
        folder = target_dir(agent, global_, project)
        if folder in seen:       # codex and pi share .agents/skills
            continue
        seen.add(folder)
        existing = {rel: folder.joinpath(*PurePosixPath(rel).parts) for rel in files}
        present = {rel: p.read_text(encoding="utf-8") for rel, p in existing.items() if p.is_file()}
        if present == files:
            done.append((folder, "up to date"))
            continue
        if present and not force:
            done.append((folder, "kept: differs from this version's skill (an older one or edited; force replaces it)"))
            continue
        for rel, text in files.items():
            path = existing[rel]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        done.append((folder, "updated" if present else "installed"))
    return done


__all__ = ["AGENT_DIRS", "SKILL_NAME", "install", "skill_files", "target_dir"]

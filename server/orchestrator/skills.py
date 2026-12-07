"""Skills: reusable instructions, chosen by rules and added to the prompts that need them.

A skill is a folder with a `SKILL.md`: YAML front matter, then markdown instructions.

    .smallagent/skills/pytest-style/SKILL.md      (project skills, committed with the code)
    ~/.smallagent/skills/<name>/SKILL.md          (user skills; SMALLAGENT_SKILLS_DIR moves them)

    ---
    name: pytest-style
    description: How tests are written in this project
    triggers: [test, pytest, fixture]       # words or phrases in the request; "re:..." is a regex
    paths: ["tests/*.py", "*_test.py"]      # globs; the skill applies when a file in play matches
    stages: [plan, edit]                    # where it is used: quick, plan, edit (default: all)
    checks: ["python -m pytest -q {tests}"] # extra verify commands while the skill is active
    ---
    - Use plain `assert`, not unittest's assert methods.
    - One behaviour per test; name it test_<function>_<case>.

A request can also name a skill: `/pytest-style add tests for calc_tax`.

Choosing a skill never costs a model call (PLAN §1: code before model). Small models also have
small contexts, so the chosen skills share a token budget (`skill_tokens`, 600 by default);
a skill that doesn't fit is left out and reported. Skill text goes into the user message, before
the context and the instruction, so system prompts stay identical and cacheable.
A project skill overrides a user skill of the same name.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from orchestrator.messages import estimate_tokens

log = logging.getLogger("smallagent")

SKILL_FILE = "SKILL.md"
STAGES = ("quick", "plan", "edit")
RESERVED = {"quick", "smart", "plan", "undo"}
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_INVOKE_RE = re.compile(r"(?<![\w/.\\-])[/$]([a-z0-9][a-z0-9_-]{0,63})(?![\w/.-])", re.IGNORECASE)
_FRONT_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)


@dataclass
class Skill:
    name: str
    description: str
    body: str
    source: Path
    scope: str = "project"                        # project | user
    triggers: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    stages: set[str] = field(default_factory=lambda: set(STAGES))
    checks: list[str] = field(default_factory=list)

    def matches_request(self, text: str) -> bool:
        low = text.lower()
        for t in self.triggers:
            if t.startswith("re:"):
                try:
                    if re.search(t[3:], text, re.IGNORECASE):
                        return True
                except re.error:
                    continue
            elif re.search(rf"(?<!\w){re.escape(t.lower())}(?!\w)", low):
                return True
        return False

    def matches_paths(self, files: list[str]) -> bool:
        for f in files:
            f = f.replace("\\", "/")
            for pat in self.paths:
                if fnmatch.fnmatch(f, pat) or ("/" not in pat and fnmatch.fnmatch(f.rsplit("/", 1)[-1], pat)):
                    return True
        return False


def _list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value if str(v).strip()]


def parse_skill(path: Path, scope: str = "project") -> Skill | None:
    """A Skill from a SKILL.md, or None (with a log line) if it is unusable."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        log.warning("skill %s unreadable: %s", path, e)
        return None
    m = _FRONT_RE.match(text.replace("\r\n", "\n"))
    meta: dict = {}
    body = text.replace("\r\n", "\n")
    if m:
        try:
            meta = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError as e:
            log.warning("skill %s: bad front matter: %s", path, e)
            return None
        body = body[m.end():]
    if not isinstance(meta, dict):
        log.warning("skill %s: front matter is not a mapping", path)
        return None
    name = str(meta.get("name") or path.parent.name).strip().lower()
    if not _NAME_RE.match(name) or name in RESERVED:
        log.warning("skill %s: unusable name %r", path, name)
        return None
    stages = {s for s in _list(meta.get("stages")) if s in STAGES} or set(STAGES)
    body = body.strip()
    if not body:
        log.warning("skill %s has no instructions", path)
        return None
    return Skill(name=name, description=str(meta.get("description") or "").strip(), body=body,
                 source=path, scope=scope, triggers=[t.strip() for t in _list(meta.get("triggers"))],
                 paths=[p.replace("\\", "/") for p in _list(meta.get("paths"))], stages=stages,
                 checks=_list(meta.get("checks")))


def user_skills_dir() -> Path:
    env = os.environ.get("SMALLAGENT_SKILLS_DIR")
    return Path(env).expanduser() if env else Path.home() / ".smallagent" / "skills"


def project_skills_dir(root: Path) -> Path:
    return Path(root) / ".smallagent" / "skills"


def load_skills(project_root: Path | None, user_dir: Path | None = None) -> list[Skill]:
    """User skills, then project skills (which override user skills of the same name)."""
    found: dict[str, Skill] = {}
    dirs = []
    if user_dir is not None:
        dirs.append((Path(user_dir), "user"))
    if project_root is not None:
        dirs.append((project_skills_dir(project_root), "project"))
    for d, scope in dirs:
        if not d.is_dir():
            continue
        for sub in sorted(d.iterdir()):
            f = sub / SKILL_FILE
            if sub.is_dir() and f.is_file() and (skill := parse_skill(f, scope)):
                found[skill.name] = skill
    return list(found.values())


def invoked(skills: list[Skill], text: str) -> list[Skill]:
    """Skills the request names with /name (or $name), in the order named."""
    by_name = {s.name: s for s in skills}
    out = []
    for m in _INVOKE_RE.finditer(text):
        s = by_name.get(m.group(1).lower())
        if s and s not in out:
            out.append(s)
    return out


def strip_invocations(skills: list[Skill], text: str) -> str:
    """The request without its /name tokens for known skills."""
    names = {s.name for s in skills}
    out = _INVOKE_RE.sub(lambda m: "" if m.group(1).lower() in names else m.group(0), text)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def select(skills: list[Skill], stage: str, request: str, files: list[str] = (),
           pinned: list[Skill] = ()) -> list[Skill]:
    """Skills for one prompt: named ones first, then those whose triggers or paths match."""
    out = [s for s in pinned if stage in s.stages]
    for s in invoked(skills, request):
        if stage in s.stages and s not in out:
            out.append(s)
    for s in skills:
        if s in out or stage not in s.stages:
            continue
        if s.matches_request(request) or (s.paths and s.matches_paths(list(files))):
            out.append(s)
    return out


@dataclass
class SkillText:
    text: str
    used: list[str]
    left_out: list[str]
    tokens: int


def render(selected: list[Skill], budget: int) -> SkillText:
    """The chosen skills as one prompt section, within `budget` tokens. Skills are kept whole
    or left out: a half instruction misleads a small model more than a missing one."""
    header = "Project skills (instructions to follow for this work):"
    used, left, parts = [], [], []
    tokens = estimate_tokens(header) if selected else 0
    for s in selected:
        part = f"## {s.name}\n{s.body}"
        cost = estimate_tokens(part)
        if tokens + cost > budget:
            left.append(s.name)
            continue
        parts.append(part)
        used.append(s.name)
        tokens += cost
    if not parts:
        return SkillText("", [], left, 0)
    return SkillText(header + "\n\n" + "\n\n".join(parts), used, left, tokens)


def describe(skills: list[Skill]) -> str:
    if not skills:
        return "no skills found"
    lines = []
    for s in skills:
        how = []
        if s.triggers:
            how.append("triggers: " + ", ".join(s.triggers))
        if s.paths:
            how.append("paths: " + ", ".join(s.paths))
        if set(s.stages) != set(STAGES):
            how.append("stages: " + ", ".join(sorted(s.stages)))
        if s.checks:
            how.append("checks: " + "; ".join(s.checks))
        lines.append(f"/{s.name} ({s.scope}, ~{estimate_tokens(s.body)} tok): {s.description or '-'}"
                     + (f"\n    {' | '.join(how)}" if how else "\n    only when named"))
    return "\n".join(lines)

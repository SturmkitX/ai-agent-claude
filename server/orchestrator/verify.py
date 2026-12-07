"""Step 4: verify proposed changes (PLAN §5.2).

Two gates:

1. **Syntax** (in process, after every subtask): changed Python files must parse. Cheap, exact,
   and the failure belongs to the subtask that just ran.
2. **Checks** (once all subtasks are done, and again after each retry): the project's commands
   from `.smallagent.yaml` (`lint`, `typecheck`, `test`; `format` is skipped because it rewrites
   files), the plan's per-subtask `check` when it is a safe command, and the commands of active
   skills. They run in a scratch copy of the project with the overlay written into it, each with
   its timeout from `timeouts_s`.

Checks run at the end rather than after each subtask because intermediate states are often
broken on purpose: after "rename calc_total" and before "update the callers", the tests fail.

A command that already fails on the untouched project is not a usable check: it is run once on
the pristine copy when it fails, and dropped (with a note) if it fails there too.

Nothing here runs through a shell. Commands are split into arguments, `{files}` and `{tests}`
expand to paths, and `python` means the project's own virtualenv if it has one.
"""

from __future__ import annotations

import ast
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from orchestrator.project import ProjectConfig

DEFAULT_TIMEOUT_S = 120
VERIFY_COMMANDS = ("lint", "typecheck", "test")      # in this order; `format` rewrites files
MAX_OUTPUT_LINES = 40
_SHELL_CHARS = re.compile(r"[;&|<>`$\n]")
_RELEVANT = re.compile(r"(error|Error|ERROR|FAILED|FAIL:|Traceback|assert|Exception|E   |"
                       r"\.py:\d+|line \d+|SyntaxError|not found|cannot|undefined)")


# --------------------------------------------------------------------------- syntax gate

def syntax_errors(files: dict[str, str]) -> list[str]:
    """'path line N: message' for each Python file that doesn't parse."""
    out = []
    for path, text in files.items():
        if not path.endswith(".py"):
            continue
        try:
            ast.parse(text, filename=path)
        except SyntaxError as e:
            line = (e.text or "").rstrip()
            out.append(f"{path} line {e.lineno}: {e.msg}" + (f"\n    {line}" if line else ""))
        except ValueError as e:                 # e.g. null bytes
            out.append(f"{path}: {e}")
    return out


# --------------------------------------------------------------------------- checks

@dataclass
class Check:
    name: str                  # lint | typecheck | test | plan:t1 | skill:NAME
    argv: list[str]
    timeout_s: float
    owner: str | None = None   # the subtask a plan check belongs to

    def display(self) -> str:
        return " ".join(self.argv)


@dataclass
class CheckResult:
    check: Check
    ok: bool
    output: str
    seconds: float
    timed_out: bool = False


@dataclass
class VerifyResult:
    ok: bool
    results: list[CheckResult] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)     # checks that fail without the change

    @property
    def failures(self) -> list[CheckResult]:
        return [r for r in self.results if not r.ok]

    def summary(self) -> str:
        if not self.results:
            return "no checks"
        return ", ".join(f"{r.check.name} {'ok' if r.ok else 'failed'} ({r.seconds:.0f} s)"
                         for r in self.results)


def is_test_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return (name.startswith("test_") and name.endswith(".py")) or name.endswith("_test.py") \
        or path.startswith("tests/") or "/tests/" in path


def affected_tests(changed: list[str], test_files: list[str], imports_of) -> list[str]:
    """Test files that are among the changed files, or import a changed Python module.
    `imports_of(path)` gives (module, name, alias) rows, as CodeIndex.imports_of does."""
    modules = set()
    for p in changed:
        if p.endswith(".py") and not is_test_file(p):
            mod = p[:-3].removesuffix("/__init__").replace("/", ".")
            modules.add(mod)
            modules.add(mod.rsplit(".", 1)[-1])
    out = [p for p in changed if is_test_file(p) and p.endswith(".py")]
    for t in test_files:
        if t in out:
            continue
        for module, name, _ in imports_of(t):
            full = f"{module}.{name}" if module and name else (module or name or "")
            if module in modules or full in modules:
                out.append(t)
                break
    return out


def split_command(cmd: str) -> list[str] | None:
    """Arguments of a command line, or None if it needs a shell (pipes, redirects, `;`)."""
    if not cmd.strip() or _SHELL_CHARS.search(cmd):
        return None
    try:
        return _split_windows(cmd) if os.name == "nt" else shlex.split(cmd)
    except ValueError:
        return None


def _split_windows(cmd: str) -> list[str]:
    # shlex's posix mode eats backslashes in Windows paths; its non-posix mode keeps quotes.
    return [a[1:-1] if len(a) > 1 and a[0] == a[-1] and a[0] in "\"'" else a
            for a in shlex.split(cmd, posix=False)]


def expand(argv: list[str], files: list[str], tests: list[str]) -> list[str]:
    out = []
    for a in argv:
        if a == "{files}":
            out.extend(files)
        elif a == "{tests}":
            out.extend(tests)
        else:
            out.append(a.replace("{files}", " ".join(files)).replace("{tests}", " ".join(tests)))
    return out


def safe_plan_check(check: str, config: ProjectConfig) -> list[str] | None:
    """The planner's `check` as arguments, when it is safe to run: no shell syntax, and its
    program is one the project's own commands already use (a model must not pick programs).
    `python -m X` counts as program `python -m X`."""
    argv = split_command(check.strip().strip("`"))
    if not argv:
        return None
    allowed = {_program(a) for c in config.commands.values() if (a := split_command(c))}
    return argv if _program(argv) in allowed else None


def _program(argv: list[str]) -> tuple[str, ...]:
    head = Path(argv[0]).name.lower().removesuffix(".exe")
    if head in ("python", "python3", "py") and len(argv) > 2 and argv[1] == "-m":
        return ("python", "-m", argv[2])
    return (head,)


def build_checks(config: ProjectConfig, changed: list[str], tests: list[str],
                 plan_checks: dict[str, str] | None = None,
                 extra: list[tuple[str, str]] | None = None) -> tuple[list[Check], list[str]]:
    """(checks to run, notes about commands that were skipped)."""
    checks, notes = [], []
    timeouts = config.timeouts_s

    def timeout(name: str) -> float:
        return float(timeouts.get(name, timeouts.get("default", DEFAULT_TIMEOUT_S)))

    for name in VERIFY_COMMANDS:
        cmd = config.commands.get(name)
        if not cmd:
            continue
        argv = split_command(cmd)
        if argv is None:
            notes.append(f"`{name}` is not run: it needs a shell (pipes, redirects or `;`)")
            continue
        if "{files}" in cmd and not changed:
            continue
        checks.append(Check(name, expand(argv, changed, tests), timeout(name)))
    seen = {tuple(c.argv) for c in checks}
    for sid, text in (plan_checks or {}).items():
        if not text:
            continue
        argv = safe_plan_check(text, config)
        if argv is None:
            continue                             # a condition in words, or an unknown program
        argv = expand(argv, changed, tests)
        if tuple(argv) not in seen:
            seen.add(tuple(argv))
            checks.append(Check(f"plan:{sid}", argv, timeout("test"), owner=sid))
    for name, cmd in extra or []:
        argv = split_command(cmd)
        if argv is None:
            notes.append(f"skill {name}: `{cmd}` is not run: it needs a shell")
            continue
        argv = expand(argv, changed, tests)
        if tuple(argv) not in seen:
            seen.add(tuple(argv))
            checks.append(Check(f"skill:{name}", argv, timeout("test")))
    return checks, notes


# --------------------------------------------------------------------------- sandbox

def _copy_ignore(config: ProjectConfig, root: Path):
    def ignore(dirpath: str, names: list[str]) -> set[str]:
        rel = Path(dirpath).resolve().relative_to(root).as_posix()
        rel = "" if rel == "." else rel + "/"
        return {n for n in names if config.ignored(rel + n)}
    return ignore


class Sandbox:
    """A scratch copy of the project (without ignored folders such as .git and .venv) into which
    the overlay is written before checks run. Created on first use, removed by close()."""

    def __init__(self, config: ProjectConfig):
        self.config = config
        self.root = Path(config.root)
        self.dir: Path | None = None
        self._written: set[str] = set()

    def ensure(self) -> Path:
        if self.dir is None:
            tmp = Path(tempfile.mkdtemp(prefix="smallagent-verify-"))
            dest = tmp / self.root.name
            shutil.copytree(self.root, dest, ignore=_copy_ignore(self.config, self.root))
            self.dir = dest
        return self.dir

    def sync(self, files: dict[str, str]) -> Path:
        """Make the copy match the project plus `files` (path -> new text)."""
        d = self.ensure()
        for path in self._written - set(files):
            src, dst = self.root / path, d / path
            if src.is_file():
                shutil.copy2(src, dst)
            elif dst.exists():
                dst.unlink()
        for path, text in files.items():
            dst = d / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text, encoding="utf-8", newline="")
        self._written = set(files)
        return d

    def close(self) -> None:
        if self.dir is not None:
            shutil.rmtree(self.dir.parent, ignore_errors=True)
            self.dir = None


def project_python(root: Path) -> str:
    """The project's virtualenv interpreter if it has one, else the orchestrator's."""
    for venv in (".venv", "venv", "env"):
        for rel in ("Scripts/python.exe", "bin/python"):
            p = root / venv / rel
            if p.is_file():
                return str(p)
    return sys.executable


def resolve_argv(argv: list[str], root: Path) -> list[str]:
    if not argv:
        return argv
    head = argv[0]
    if Path(head).name.lower().removesuffix(".exe") in ("python", "python3"):
        return [project_python(root), *argv[1:]]
    return [shutil.which(head) or head, *argv[1:]]


def run_check(check: Check, cwd: Path, project_root: Path) -> CheckResult:
    t0 = time.monotonic()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        p = subprocess.run(resolve_argv(check.argv, project_root), cwd=cwd, capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           timeout=check.timeout_s, env=env, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or "") if isinstance(e.stdout, str) else "") + \
              ((e.stderr or "") if isinstance(e.stderr, str) else "")
        return CheckResult(check, False, out + f"\n(timed out after {check.timeout_s:.0f} s)",
                           time.monotonic() - t0, timed_out=True)
    except OSError as e:
        return CheckResult(check, False, f"could not run {check.argv[0]}: {e}", time.monotonic() - t0)
    out = (p.stdout or "") + ("\n" if p.stdout and p.stderr else "") + (p.stderr or "")
    return CheckResult(check, p.returncode == 0, out, time.monotonic() - t0)


class Verifier:
    """Runs a list of checks against overlay states, remembering which checks already fail on
    the untouched project."""

    def __init__(self, config: ProjectConfig):
        self.config = config
        self.sandbox = Sandbox(config)
        self._pristine: dict[tuple[str, ...], bool] = {}

    def run(self, checks: list[Check], files: dict[str, str]) -> VerifyResult:
        res = VerifyResult(ok=True)
        if not checks:
            return res
        d = self.sandbox.sync(files)
        for c in checks:
            r = run_check(c, d, self.config.root)
            if not r.ok and not r.timed_out and not self._passes_pristine(c, files):
                res.dropped.append(f"`{c.display()}` already fails without the change; "
                                   "it was not used as a check")
                continue
            res.results.append(r)
        res.ok = all(r.ok for r in res.results)
        return res

    def _passes_pristine(self, c: Check, files: dict[str, str]) -> bool:
        """Whether the command passes on the untouched project. A command that names a file
        the change creates is about the change (a new test for new code fails without it), so
        it is kept as a check without a baseline run."""
        if any(a in files and not (self.config.root / a).exists() for a in c.argv):
            return True
        key = tuple(c.argv)
        if key not in self._pristine:
            d = self.sandbox.sync({})
            self._pristine[key] = run_check(c, d, self.config.root).ok
            self.sandbox.sync(files)
        return self._pristine[key]

    def close(self) -> None:
        self.sandbox.close()


# --------------------------------------------------------------------------- feedback

def trim_output(text: str, max_lines: int = MAX_OUTPUT_LINES) -> str:
    """The first relevant ~40 lines of a command's output, plus its last line (PLAN §5.2:
    small models read the start of an error better than a wall of progress dots)."""
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    first = next((i for i, ln in enumerate(lines) if _RELEVANT.search(ln)), 0)
    start = max(0, first - 3)
    out = lines[start:start + max_lines]
    if start > 0:
        out.insert(0, f"[... {start} lines]")
    if start + max_lines < len(lines):
        out.append(f"[... {len(lines) - start - max_lines - 1} lines]")
        out.append(lines[-1])
    return "\n".join(out)


def attribute(failure: CheckResult, owners: dict[str, list[str]], order: list[str]) -> list[str]:
    """Subtask ids a failure most likely belongs to, most likely first. A plan check belongs to
    its subtask; otherwise subtasks whose files the output names (latest first); otherwise the
    latest subtask. `owners` maps subtask id -> files; `order` is the execution order."""
    if failure.check.owner and failure.check.owner in owners:
        return [failure.check.owner]
    out = failure.output.replace("\\", "/")
    named = []
    for sid in reversed(order):
        for f in owners.get(sid, []):
            base = f.rsplit("/", 1)[-1]
            if f in out or re.search(rf"(?<![\w.-]){re.escape(base)}\b", out):
                named.append(sid)
                break
    rest = [s for s in reversed(order) if s not in named]
    return named + rest

"""M5 tests: the syntax gate, checks in a scratch copy, the escalation loop (L0 -> L1 -> report),
apply mode with checkpoints and undo, and skills. Model calls go to test_m4's FakeModel."""

import asyncio
import json
import shutil
import textwrap
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from orchestrator import pipeline
from orchestrator import skills as sk
from orchestrator.checkpoint import (ApplyError, apply_changes, list_checkpoints, to_disk, undo)
from orchestrator.config import Settings
from orchestrator.context.engine import ContextEngine, Workspace
from orchestrator.context.ranker import parse_request
from orchestrator.llm import LlamaSwap
from orchestrator.project import ProjectConfig, load_project
from orchestrator.server import create_app
from orchestrator.verify import (Check, CheckResult, Verifier, affected_tests, attribute,
                                 build_checks, safe_plan_check, split_command, syntax_errors,
                                 trim_output)
from test_m4 import FIXTURE, FakeModel, collect, plan_json

# A check that passes on the fixture and fails while calc_tax is broken (fast: no pytest run).
CHECK_PY = textwrap.dedent("""\
    from invoicer.totals import calc_tax
    assert calc_tax(10) == 2.0, "calc_tax(10) should be 2.0"
    print("ok")
    """)

PLAN_T1 = plan_json(("t1", "edit", "Use a TAX_RATE constant in calc_tax", ["invoicer/totals.py"], ["calc_tax"]),
                    summary="Add TAX_RATE")
RENAME = ("invoicer/totals.py\n<<<<<<< SEARCH\n    return round_cents(amount * 0.2)\n=======\n"
          "    return round_cents(amount * 0.20)\n>>>>>>> REPLACE\n")
# Uses TAX_RATE without defining it: parses and imports fine, fails the check with a NameError.
BAD = ("invoicer/totals.py\n<<<<<<< SEARCH\n    return round_cents(amount * 0.2)\n=======\n"
       "    return round_cents(amount * TAX_RATE)\n>>>>>>> REPLACE\n")
USELESS = ("invoicer/totals.py\n<<<<<<< SEARCH\n    \"\"\"The tax due on an amount.\"\"\"\n=======\n"
           "    \"\"\"The tax due on an amount (20%).\"\"\"\n>>>>>>> REPLACE\n")
GOOD = ("invoicer/totals.py\n<<<<<<< SEARCH\nfrom invoicer.money import round_cents\n=======\n"
        "from invoicer.money import round_cents\n\nTAX_RATE = 0.2\n>>>>>>> REPLACE\n")


def make_repo(tmp_path, commands=None, mode="propose", extra_files=None) -> Workspace:
    repo = tmp_path / "invoicer"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    cmds = commands if commands is not None else {"test": "python check.py"}
    cfg = {"languages": ["python"], "commands": cmds, "timeouts_s": {"test": 60}, "mode": mode}
    (repo / ".smallagent.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    (repo / "check.py").write_text(CHECK_PY, encoding="utf-8")
    for p, text in (extra_files or {}).items():
        (repo / p).parent.mkdir(parents=True, exist_ok=True)
        (repo / p).write_text(text, encoding="utf-8")
    ws = Workspace(repo, tmp_path / "index")
    ws.refresh(force=True)
    return ws


def run_smart(ws, fake, request="Use a TAX_RATE constant in calc_tax", **settings):
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    skills = settings.pop("skills", None)
    s = Settings(plan_cache_s=0, **settings)
    events = asyncio.run(collect(pipeline.smart({}, request, ws, parse_request(request), llm, s,
                                                skills=skills or sk.load_skills(ws.root, None))))
    progress = [e.text for e in events if isinstance(e, pipeline.Progress)]
    text = "".join(e.text for e in events if isinstance(e, pipeline.Text))
    result = next(e for e in events if isinstance(e, pipeline.Result))
    return result, progress, text


def edit_calls(fake):
    return [r for r in fake.requests if "Task t" in json.dumps(r.get("messages", ""))
            and "response_format" not in r]


# ------------------------------------------------------------------ syntax gate

def test_syntax_errors():
    assert syntax_errors({"a.py": "def f():\n    return 1\n", "b.txt": "def ("}) == []
    (err,) = syntax_errors({"a.py": "def f(:\n    pass\n"})
    assert err.startswith("a.py line 1:")


def test_a_change_that_does_not_parse_is_retried(tmp_path):
    ws = make_repo(tmp_path, commands={})
    broken = RENAME.replace("amount * 0.20)", "amount * 0.20")          # unbalanced parenthesis
    fake = FakeModel(PLAN_T1, {"t1": [broken, RENAME]})
    result, progress, _ = run_smart(ws, fake)
    (r,) = result.results
    assert r.ok and r.attempts == 2
    retry = edit_calls(fake)[1]["messages"][-1]["content"]
    assert "does not parse" in retry and "invoicer/totals.py line" in retry
    ws.close()


# ------------------------------------------------------------------ checks: building blocks

def test_split_command_refuses_shell_syntax():
    assert split_command("ruff check {files}") == ["ruff", "check", "{files}"]
    assert split_command('pytest -k "a and b"') == ["pytest", "-k", "a and b"]
    for bad in ("pytest | tee x", "a; b", "a && b", "echo $HOME", "x > y", ""):
        assert split_command(bad) is None


def test_plan_checks_only_run_programs_the_project_uses(tmp_path):
    cfg = ProjectConfig(root=tmp_path, commands={"test": "python -m pytest -q {tests}", "lint": "ruff check {files}"})
    assert safe_plan_check("pytest tests/test_totals.py", cfg) is None              # not the same program
    assert safe_plan_check("python -m pytest tests/test_totals.py", cfg) == ["python", "-m", "pytest", "tests/test_totals.py"]
    assert safe_plan_check("`ruff check invoicer`", cfg) == ["ruff", "check", "invoicer"]
    assert safe_plan_check("python -c 'import os'", cfg) is None
    assert safe_plan_check("rm -rf /", cfg) is None
    assert safe_plan_check("calc_tax uses TAX_RATE", cfg) is None


def test_build_checks_expands_and_skips(tmp_path):
    cfg = ProjectConfig(root=tmp_path, commands={
        "format": "ruff format {files}", "lint": "ruff check {files}", "test": "python -m pytest -q {tests}",
        "typecheck": "mypy . | tee log"}, timeouts_s={"test": 30})
    checks, notes = build_checks(cfg, ["a.py", "b.py"], ["tests/test_a.py"],
                                 {"t1": "python -m pytest -q tests/test_a.py", "t2": "it works"},
                                 [("style", "ruff check --select E {files}")])
    assert [c.name for c in checks] == ["lint", "test", "skill:style"]      # format skipped; plan dup dropped
    assert checks[0].argv == ["ruff", "check", "a.py", "b.py"]
    assert checks[1].argv[-1] == "tests/test_a.py" and checks[1].timeout_s == 30
    assert any("typecheck" in n and "shell" in n for n in notes)


def test_affected_tests_follow_imports(tmp_path):
    imports = {"tests/test_totals.py": [("invoicer.totals", "calc_tax", "")],
               "tests/test_report.py": [("invoicer", "report", "")]}
    got = affected_tests(["invoicer/totals.py", "tests/test_new.py"], list(imports) + ["tests/test_new.py"],
                         lambda p: imports.get(p, []))
    assert got == ["tests/test_new.py", "tests/test_totals.py"]
    assert affected_tests(["invoicer/report.py"], list(imports), lambda p: imports.get(p, [])) == ["tests/test_report.py"]


def test_trim_output_keeps_the_relevant_start_and_the_last_line():
    noise = [f"collecting {i}" for i in range(60)]
    text = "\n".join(noise + ["Traceback (most recent call last):", "  File x.py, line 3",
                              "AssertionError: boom"] + [f"more {i}" for i in range(80)] + ["1 failed in 0.1s"])
    out = trim_output(text).splitlines()
    assert out[0].startswith("[... ") and "Traceback (most recent call last):" in out
    assert out[-1] == "1 failed in 0.1s" and len(out) <= 44


def test_attribute_prefers_named_files_then_the_latest():
    owners = {"t1": ["invoicer/totals.py"], "t2": ["invoicer/report.py"]}
    def fail(out, owner=None):
        return CheckResult(Check("test", ["x"], 1, owner=owner), False, out, 0)
    assert attribute(fail('File "C:\\r\\invoicer\\totals.py", line 3'), owners, ["t1", "t2"]) == ["t1", "t2"]
    assert attribute(fail("something broke"), owners, ["t1", "t2"]) == ["t2", "t1"]
    assert attribute(fail("totals.py and report.py"), owners, ["t1", "t2"])[0] == "t2"
    assert attribute(fail("x", owner="t1"), owners, ["t1", "t2"]) == ["t1"]


def test_verifier_runs_in_a_scratch_copy_and_drops_checks_failing_without_the_change(tmp_path):
    ws = make_repo(tmp_path, extra_files={"always_fails.py": "raise SystemExit(3)\n"})
    v = Verifier(load_project(ws.root))
    orig = (ws.root / "invoicer/totals.py").read_text()
    bad = orig.replace("amount * 0.2)", "amount * TAX_RATE)")
    checks = [Check("test", ["python", "check.py"], 60), Check("lint", ["python", "always_fails.py"], 60)]
    try:
        r = v.run(checks, {"invoicer/totals.py": bad})
        assert not r.ok and [x.check.name for x in r.results] == ["test"]
        assert "NameError" in r.failures[0].output and "TAX_RATE" in r.failures[0].output
        assert len(r.dropped) == 1 and "already fails without the change" in r.dropped[0]
        r = v.run(checks[:1], {"invoicer/totals.py": bad + "\nTAX_RATE = 0.2\n"})
        assert r.ok and r.results[0].ok
        assert v.sandbox.dir is not None and v.sandbox.dir != ws.root
        assert (ws.root / "invoicer/totals.py").read_text() == orig                # project untouched
    finally:
        v.close()
    assert v.sandbox.dir is None
    ws.close()


def test_a_new_test_for_new_code_is_not_mistaken_for_a_broken_suite(tmp_path):
    """Without the change the new test file doesn't exist, so the baseline run leaves it out
    instead of counting the command as already failing."""
    ws = make_repo(tmp_path)
    v = Verifier(load_project(ws.root))
    check = Check("test", ["python", "tests/check_new.py"], 60)
    try:
        r = v.run([check], {"tests/check_new.py": "raise SystemExit('new test fails')\n"})
        assert not r.ok and not r.dropped and "new test fails" in r.failures[0].output
        r = v.run([check], {"tests/check_new.py": "print('fine')\n"})
        assert r.ok and r.results[0].ok
    finally:
        v.close()
        ws.close()


def test_a_timeout_is_a_failure(tmp_path):
    ws = make_repo(tmp_path, extra_files={"slow.py": "import time\ntime.sleep(10)\n"})
    v = Verifier(load_project(ws.root))
    try:
        r = v.run([Check("test", ["python", "slow.py"], 0.5)], {})
        assert not r.ok and r.failures[0].timed_out and "timed out" in r.failures[0].output
    finally:
        v.close()
        ws.close()


# ------------------------------------------------------------------ the escalation loop

def test_failing_check_retries_then_escalates_with_reasoning_then_passes(tmp_path):
    ws = make_repo(tmp_path)
    fake = FakeModel(PLAN_T1, {"t1": [BAD, USELESS, GOOD]})
    result, progress, text = run_smart(ws, fake)
    (r,) = result.results
    assert r.ok and r.level == 2 and result.verify.ok
    assert "TAX_RATE = 0.2" in result.files["invoicer/totals.py"][1]
    joined = "\n".join(progress)
    assert "✗ test failed" in joined and "NameError" in joined
    assert "retrying t1 with the failure (L0, reasoning off)" in joined
    assert "retrying t1 with the failure (L1, reasoning on)" in joined
    assert "✓ checks passed" in joined
    assert "Checks passed" in text and "2 fix attempt(s)" in text and "reached L1" in text

    first, l0, l1 = edit_calls(fake)
    assert l0["chat_template_kwargs"] == {"enable_thinking": False} and "grammar" in l0
    assert l1["chat_template_kwargs"] == {"enable_thinking": True} and "grammar" not in l1
    assert l1["thinking_budget_tokens"] == Settings().fix_thinking_budget
    for call in (l0, l1):
        assert len(call["messages"]) == 2                     # no transcript, only fresh context
        user = call["messages"][1]["content"]
        assert "already in the files above" in user and "$ python check.py" in user
        assert "name 'TAX_RATE' is not defined" in user
        assert user.rstrip().endswith("Write the SEARCH/REPLACE blocks.")   # the task stays last
    assert "amount * TAX_RATE" in l0["messages"][1]["content"]   # sees its own change in the file
    ws.close()


def test_checks_that_keep_failing_end_in_a_clear_report(tmp_path):
    ws = make_repo(tmp_path, mode="apply")
    fake = FakeModel(PLAN_T1, {"t1": [BAD, USELESS, USELESS.replace("(20%)", "(twenty percent)")]})
    result, progress, text = run_smart(ws, fake)
    assert not result.verify.ok and result.results[0].level == 2
    assert any("no retries are left" in p for p in progress)
    assert "**Checks failed** after the retries: `python check.py`" in text
    assert "NameError" in text and "```diff" in text
    assert "nothing was written, because the checks failed" in text
    assert result.checkpoint is None and "TAX_RATE" not in (ws.root / "invoicer/totals.py").read_text()
    ws.close()


def test_retries_go_to_the_subtask_the_failure_names(tmp_path):
    plan = plan_json(("t1", "edit", "Use TAX_RATE in calc_tax", ["invoicer/totals.py"], ["calc_tax"]),
                     ("t2", "edit", "Document render_line", ["invoicer/report.py"], ["render_line"]))
    doc = ("invoicer/report.py\n<<<<<<< SEARCH\ndef render_line(description: str, amount: float) -> str:\n=======\n"
           "def render_line(description: str, amount: float) -> str:  # one line\n>>>>>>> REPLACE\n")
    report_src = (FIXTURE / "invoicer/report.py").read_text()
    if "def render_line(description: str, amount: float) -> str:" not in report_src:
        pytest.skip("fixture changed")
    ws = make_repo(tmp_path)
    fake = FakeModel(plan, {"t1": [BAD, GOOD], "t2": [doc]})
    result, progress, _ = run_smart(ws, fake)
    assert result.verify.ok
    by_id = {r.subtask.id: r for r in result.results}
    assert by_id["t1"].level == 1 and by_id["t2"].level == 0       # the output names totals.py
    ws.close()


def test_no_checks_configured_is_said_once(tmp_path):
    ws = make_repo(tmp_path, commands={})
    fake = FakeModel(PLAN_T1, {"t1": [RENAME]})
    result, progress, text = run_smart(ws, fake)
    assert result.results[0].ok and result.verify is None
    assert sum("no checks to run" in p for p in progress) == 1
    ws.close()


def test_verify_can_be_turned_off(tmp_path):
    ws = make_repo(tmp_path)
    fake = FakeModel(PLAN_T1, {"t1": [RENAME]})
    result, progress, _ = run_smart(ws, fake, verify=False)
    assert result.verify is None and not any("check" in p for p in progress)
    ws.close()


# ------------------------------------------------------------------ apply and undo

def test_to_disk_keeps_line_endings():
    assert to_disk("a\nb\n", b"x\r\ny\r\n") == b"a\r\nb\r\n"
    assert to_disk("a\nb\n", b"x\ny\n") == b"a\nb\n"
    assert to_disk("a\nb\n", None) == b"a\nb\n"


def test_apply_writes_with_a_checkpoint_and_undo_restores_bytes(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "crlf.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    (root / "lf.py").write_bytes(b"a = 1\n")
    changed = {"crlf.py": ("x = 1\ny = 2\n", "x = 10\ny = 2\n"),
               "lf.py": ("a = 1\n", "a = 2\n"),
               "pkg/new.py": (None, "n = 1\n")}
    cp = apply_changes(root, changed, label="change things")
    assert (root / "crlf.py").read_bytes() == b"x = 10\r\ny = 2\r\n"
    assert (root / "lf.py").read_bytes() == b"a = 2\n"
    assert (root / "pkg/new.py").read_bytes() == b"n = 1\n"
    assert (root / ".smallagent/checkpoints/.gitignore").read_text().strip() == "*"
    assert [c.id for c in list_checkpoints(root)] == [cp.id]

    r = undo(root)
    assert sorted(r.restored) == ["crlf.py", "lf.py"] and r.deleted == ["pkg/new.py"]
    assert (root / "crlf.py").read_bytes() == b"x = 1\r\ny = 2\r\n"
    assert (root / "lf.py").read_bytes() == b"a = 1\n" and not (root / "pkg/new.py").exists()
    assert list_checkpoints(root) == []
    with pytest.raises(ApplyError, match="nothing to undo"):
        undo(root)


def test_apply_refuses_files_changed_during_the_run(tmp_path):
    (tmp_path / "a.py").write_text("a = 1\n")
    with pytest.raises(ApplyError, match="changed on disk"):
        apply_changes(tmp_path, {"a.py": ("a = 0\n", "a = 2\n"), "b.py": (None, "b = 1\n")})
    assert (tmp_path / "a.py").read_text() == "a = 1\n" and not (tmp_path / "b.py").exists()
    with pytest.raises(ApplyError, match="outside the project"):
        apply_changes(tmp_path, {"../evil.py": (None, "x")})


def test_undo_refuses_to_lose_later_edits_unless_forced(tmp_path):
    (tmp_path / "a.py").write_text("a = 1\n")
    apply_changes(tmp_path, {"a.py": ("a = 1\n", "a = 2\n")})
    (tmp_path / "a.py").write_text("a = 3  # edited by hand\n")
    with pytest.raises(ApplyError, match="changed after smallagent wrote them"):
        undo(tmp_path)
    undo(tmp_path, force=True)
    assert (tmp_path / "a.py").read_text() == "a = 1\n"


def test_apply_mode_end_to_end_then_undo_from_the_chat(tmp_path):
    ws = make_repo(tmp_path, mode="apply")
    totals = ws.root / "invoicer/totals.py"
    totals.write_bytes(totals.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))   # a CRLF checkout
    before = totals.read_bytes()
    fake = FakeModel(PLAN_T1, {"t1": [BAD + "\n" + GOOD]})
    result, progress, text = run_smart(ws, fake)
    assert result.verify.ok and result.checkpoint is not None
    after = totals.read_bytes()
    assert b"TAX_RATE = 0.2\r\n" in after and b"\n" not in after.replace(b"\r\n", b"")
    assert "Written to disk" in text and "/undo" in text
    assert any(p.startswith("✓ wrote 1 file(s)") for p in progress)

    engine = ContextEngine(tmp_path / "idx", ws.root)
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    events = asyncio.run(collect(pipeline.run({"model": "smart", "messages": [{"role": "user", "content": "/undo"}]},
                                              llm, Settings(), engine)))
    reply = "".join(e.text for e in events if isinstance(e, pipeline.Text))
    assert f"Undid checkpoint `{result.checkpoint.id}`" in reply and "invoicer/totals.py" in reply
    assert totals.read_bytes() == before
    engine.close()
    ws.close()


def test_settings_mode_overrides_the_project(tmp_path):
    ws = make_repo(tmp_path, mode="propose")
    fake = FakeModel(PLAN_T1, {"t1": [BAD + "\n" + GOOD]})
    result, _, _ = run_smart(ws, fake, mode="apply")
    assert result.checkpoint is not None and "TAX_RATE" in (ws.root / "invoicer/totals.py").read_text()
    ws.close()


def test_agentctl_undo(tmp_path, capsys):
    from scripts import agentctl
    (tmp_path / "a.py").write_text("a = 1\n")
    cp = apply_changes(tmp_path, {"a.py": ("a = 1\n", "a = 2\n")}, label="x")
    assert agentctl.main(["undo", "--list", "-w", str(tmp_path)]) == 0
    assert cp.id in capsys.readouterr().out
    assert agentctl.main(["undo", "-w", str(tmp_path)]) == 0
    assert "restored a.py" in capsys.readouterr().out and (tmp_path / "a.py").read_text() == "a = 1\n"
    assert agentctl.main(["undo", "-w", str(tmp_path)]) == 1


# ------------------------------------------------------------------ skills

def write_skill(base: Path, name: str, front: str, body: str = "- Do the thing.") -> Path:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\n{textwrap.dedent(front).strip()}\n---\n{body}\n", encoding="utf-8")
    return d / "SKILL.md"


def test_parse_skill_and_bad_skills(tmp_path):
    s = sk.parse_skill(write_skill(tmp_path, "money", """\
        name: money
        description: Money rules
        triggers: [currency, "re:\\\\bcents?\\\\b"]
        paths: ["invoicer/money.py"]
        stages: [edit, bogus]
        checks: "python check.py"
        """, "- Round with round_cents."))
    assert s.name == "money" and s.stages == {"edit"} and s.checks == ["python check.py"]
    assert s.matches_request("Add a currency code") and s.matches_request("round to 5 cents")
    assert not s.matches_request("the currencyless path")
    assert s.matches_paths(["invoicer/money.py"]) and not s.matches_paths(["invoicer/report.py"])
    assert sk.parse_skill(write_skill(tmp_path, "quick", "description: reserved")) is None
    assert sk.parse_skill(write_skill(tmp_path, "empty", "name: empty", body="")) is None
    assert sk.parse_skill(write_skill(tmp_path, "badyaml", "name: [unclosed")) is None
    nofront = tmp_path / "plain" / "SKILL.md"
    nofront.parent.mkdir()
    nofront.write_text("Just instructions.\n")
    assert sk.parse_skill(nofront).name == "plain"


def test_project_skills_override_user_skills(tmp_path):
    user, proj = tmp_path / "user", tmp_path / "proj"
    write_skill(user, "style", "description: user version", "user body")
    write_skill(user, "only-user", "description: u")
    write_skill(sk.project_skills_dir(proj), "style", "description: project version", "project body")
    found = {s.name: s for s in sk.load_skills(proj, user)}
    assert found["style"].body == "project body" and found["style"].scope == "project"
    assert found["only-user"].scope == "user"


def test_select_invoke_strip_and_budget(tmp_path):
    a = sk.parse_skill(write_skill(tmp_path, "tests", "triggers: [pytest]\nstages: [plan, edit]", "T" * 300))
    b = sk.parse_skill(write_skill(tmp_path, "money", "paths: ['*money.py']", "M" * 300))
    c = sk.parse_skill(write_skill(tmp_path, "explicit", "description: only when named", "E"))
    skills = [a, b, c]
    assert sk.select(skills, "edit", "write pytest tests", ["x/money.py"]) == [a, b]
    assert sk.select(skills, "quick", "write pytest tests") == []                 # stage filter
    assert sk.select(skills, "edit", "/explicit fix it") == [c]
    assert sk.invoked(skills, "use /explicit and /nope, not a/explicit") == [c]
    assert sk.strip_invocations(skills, "/explicit fix  src/explicit.py now") == "fix src/explicit.py now"
    r = sk.render([a, b], budget=150)
    assert r.used == ["tests"] and r.left_out == ["money"] and r.text.startswith("Project skills")
    assert sk.render([], 100).text == ""


def test_skills_reach_the_plan_and_subtask_prompts_and_add_checks(tmp_path):
    ws = make_repo(tmp_path, commands={})
    write_skill(sk.project_skills_dir(ws.root), "tax-rules", """\
        description: Tax constants
        paths: ["invoicer/totals.py"]
        stages: [edit]
        checks: ["python check.py"]
        """, "- Tax rates live in module-level constants.")
    write_skill(sk.project_skills_dir(ws.root), "planning", "stages: [plan]", "- Prefer one subtask.")
    fake = FakeModel(PLAN_T1, {"t1": [BAD, GOOD]})
    result, progress, text = run_smart(ws, fake, request="/planning Use a TAX_RATE constant in calc_tax")
    plan_call = next(r for r in fake.requests if "response_format" in r and "subtasks" in json.dumps(r))
    plan_user = plan_call["messages"][1]["content"]
    assert "Prefer one subtask." in plan_user and "/planning" not in plan_user
    assert "module-level constants" not in plan_user                       # an edit-stage skill
    first = edit_calls(fake)[0]["messages"][1]["content"]
    assert "Tax rates live in module-level constants." in first and "Prefer one subtask." not in first
    assert first.index("Project skills") < first.index("Task t1")
    assert fake.requests[0]["messages"][0]["content"] == plan_call["messages"][0]["content"]   # system untouched
    # the skill's check ran, failed on RENAME, and the L0 fix made it pass
    assert any("checking: skill:tax-rules" in p for p in progress) and result.verify.ok
    assert result.skills == ["planning", "tax-rules"] and "skills used: planning, tax-rules" in text
    ws.close()


def test_quick_route_adds_skills_before_the_question(tmp_path, monkeypatch):
    skills_dir = tmp_path / "user-skills"
    write_skill(skills_dir, "terse", "triggers: [explain]\nstages: [quick]", "- Answer in one sentence.")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/running":
            return httpx.Response(200, json={"running": []})
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    s = Settings(skills_dir=skills_dir, workspace=None, index_dir=tmp_path / "i")
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(handler))
    with TestClient(create_app(s, llm, ContextEngine(tmp_path / "i"))) as c:
        r = c.post("/v1/chat/completions", json={"model": "quick", "messages": [
            {"role": "user", "content": "explain what a closure is"}]})
    assert r.status_code == 200 and "skills: terse" in r.json()["choices"][0]["message"]["content"]
    last = seen[-1]["messages"][-1]["content"]
    assert "Answer in one sentence." in last and last.rstrip().endswith("explain what a closure is")
    assert "Answer in one sentence." not in seen[-1]["messages"][0]["content"]


def test_agentctl_skills_lists_them(tmp_path, capsys, monkeypatch):
    from scripts import agentctl
    monkeypatch.setenv("SMALLAGENT_SKILLS_DIR", str(tmp_path / "none"))
    write_skill(sk.project_skills_dir(tmp_path), "style", "description: House style\ntriggers: [refactor]")
    assert agentctl.main(["skills", "-w", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "/style (project" in out and "House style" in out and "triggers: refactor" in out

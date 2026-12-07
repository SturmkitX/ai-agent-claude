"""M6 sweep plumbing, without models: a fake llama-server answers every call with an unusable
plan, so each bench task fails fast, but every step of a sweep job still runs (start the server,
wait for /health, run bench/run.py against it, stop the server, resume, report)."""

import json
import sys
import tarfile
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import sweep  # noqa: E402

FAKE_SERVER = textwrap.dedent('''\
    import json, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    if "--version" in sys.argv:
        print("version: 0 (fake)", file=sys.stderr); sys.exit(0)
    port = int(sys.argv[sys.argv.index("--port") + 1])

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            self._send({"status": "ok"})
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self._send({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                        "timings": {"prompt_n": 100, "predicted_n": 50}})
    HTTPServer(("127.0.0.1", port), H).serve_forever()
    ''')

SWEEP = textwrap.dedent("""\
    suite: m4
    defaults:
      args: "-c 8192 -fa on"
      env: { SMALLAGENT_CTX: "8192" }
    configs:
      - name: a
        model: org/Repo-GGUF/model-a.gguf
      - name: b
        model: org/Repo-GGUF/model-b.gguf
        args: "-c 4096 -fa off"
        env: { SMALLAGENT_PLAN_THINKING: "0" }
    """)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    for name in ("model-a.gguf", "model-b.gguf"):
        (models / name).write_bytes(b"x")
    monkeypatch.setattr(sweep, "MODELS_DIR", models)
    monkeypatch.setattr(sweep, "BASE_PORT", 9180)
    fake = tmp_path / "fake_server.py"
    fake.write_text(FAKE_SERVER)
    sweep_file = tmp_path / "s.yaml"
    sweep_file.write_text(SWEEP)
    return sweep_file, f'"{sys.executable}" "{fake}"', tmp_path / "out"


def test_load_sweep_merges_defaults(setup):
    sweep_file, _, _ = setup
    _, configs = sweep.load_sweep(sweep_file)
    a, b = configs
    assert (a.repo, a.file, a.args) == ("org/Repo-GGUF", "model-a.gguf", ["-c", "8192", "-fa", "on"])
    assert b.args == ["-c", "4096", "-fa", "off"]
    assert b.env == {"SMALLAGENT_CTX": "8192", "SMALLAGENT_PLAN_THINKING": "0"}


def test_the_m6_sweep_file_is_valid():
    _, configs = sweep.load_sweep(ROOT / "bench" / "sweep" / "m6.yaml")
    assert len(configs) >= 8 and all(c.file.endswith(".gguf") for c in configs)
    assert any(c.env.get("SMALLAGENT_PLAN_THINKING") == "0" for c in configs)


def test_a_sweep_runs_resumes_and_reports(setup, capsys):
    sweep_file, server, out = setup
    args = ["run", str(sweep_file), "--runs", "1", "--parallel", "2", "--task", "rename-symbol",
            "--server", server, "--out", str(out), "--start-timeout", "30"]
    assert sweep.main(args) == 0
    for cfg in ("a", "b"):
        data = json.loads((out / cfg / "run1.json").read_text())
        assert data["complete"] and data["results"][0]["task"] == "rename-symbol"
        assert data["results"][0]["pass"] is False             # the fake plan is unusable
        assert "-fa" in (out / cfg / "server-run1.log").read_text().splitlines()[0]
    assert "plan_thinking\": false" in (out / "b" / "run1.json").read_text()   # env reached the bench
    printed = capsys.readouterr().out
    assert "a run 1: 0/1 passed" in printed and "b run 1: 0/1 passed" in printed

    assert sweep.main(args) == 0                                 # resume: nothing left to do
    assert "0 to run" in capsys.readouterr().out

    report = (out / "report.md").read_text()
    assert "| a | 1 | 0% (0/1) |" in report and "rename-symbol" in report
    summary = json.loads((out / "summary.json").read_text())
    assert summary[1]["fa"] == "off" and summary[0]["mean_prompt_tokens"] > 0   # plan tokens counted


def test_report_estimates_wall_time_from_hw_json(setup, tmp_path):
    sweep_file, server, out = setup
    sweep.main(["run", str(sweep_file), "--runs", "1", "--only", "a", "--task", "rename-symbol",
                "--server", server, "--out", str(out), "--start-timeout", "30"])
    hw = {"hardware": {"cpu_name": "cpu", "gpus": []}, "runs": [
        {"file": "model-a.gguf", "backend": "cpu", "fa": "on", "ok": True, "pp_ts": 10.0, "tg_ts": 5.0},
        {"file": "model-a.gguf", "backend": "cuda12", "fa": "off", "ok": True, "pp_ts": 99.0, "tg_ts": 99.0}]}
    (tmp_path / "hw.json").write_text(json.dumps(hw))
    sweep.main(["report", str(sweep_file), "--only", "a", "--out", str(out), "--hw", str(tmp_path / "hw.json")])
    (s,) = json.loads((out / "summary.json").read_text())
    expected = s["mean_prompt_tokens"] / 10 + s["mean_generated_tokens"] / 5
    assert list(s["estimated_s"]) == ["cpu"]                     # the fa=off run doesn't match
    assert abs(s["estimated_s"]["cpu"] - expected) <= 1


def test_bundle_has_the_code_and_no_weights(tmp_path):
    from scripts import cloud_bundle
    n, _ = cloud_bundle.build(tmp_path / "b.tar.gz")
    names = tarfile.open(tmp_path / "b.tar.gz").getnames()
    assert n == len(names) and "smallagent/scripts/cloud/setup.sh" in names
    assert "smallagent/bench/sweep.py" in names and "smallagent/bench/results/hw.json" in names
    assert not [x for x in names if x.startswith(("smallagent/models/", "smallagent/runtime/", "smallagent/.venv/"))]
    setup_sh = tarfile.open(tmp_path / "b.tar.gz").extractfile("smallagent/scripts/cloud/setup.sh").read()
    assert b"\r\n" not in setup_sh

"""agentctl: one entry point for the smallagent scripts.

    agentctl detect                         suggest a hardware profile
    agentctl fetch-runtime --backend cpu    download/build llama.cpp
    agentctl fetch-models --profile gpu-4g  download profile models (asks first)
    agentctl bench-hw                       llama-bench -> bench/results/hw.md
    agentctl fetch-swap                     download llama-swap
    agentctl render --profile gpu-4g        write runtime/llama-swap.yaml
    agentctl up --profile gpu-4g [--detach] start llama-swap (FIM preloaded) + orchestrator
    agentctl status                         loaded models, RAM / VRAM, orchestrator
    agentctl down                           stop everything
    agentctl serve                          run only the orchestrator, in the foreground
    agentctl undo [--workspace DIR]         revert the last apply (--list, --id ID, --force)
    agentctl skills [--workspace DIR]       list the skills the orchestrator would use
    agentctl bundle                         pack the project for a rented GPU machine (M6 sweep)
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import (bench_hw, cloud_bundle, detect_hw, fetch_llamacpp, fetch_llamaswap,  # noqa: E402
                     fetch_models, project_cmds, render_swap_config, stack)

COMMANDS = {
    "detect": detect_hw.main,
    "fetch-runtime": fetch_llamacpp.main,
    "fetch-models": fetch_models.main,
    "bench-hw": bench_hw.main,
    "fetch-swap": fetch_llamaswap.main,
    "render": render_swap_config.main,
    "up": lambda a: stack.main(a, "up"),
    "down": lambda a: stack.main(a, "down"),
    "status": lambda a: stack.main(a, "status"),
    "undo": project_cmds.undo_main,
    "skills": project_cmds.skills_main,
    "bundle": cloud_bundle.main,
    "serve": lambda a: __import__("orchestrator.server", fromlist=["main"]).main(a),
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__.strip())
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())

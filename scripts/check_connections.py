#!/usr/bin/env python3
"""Connectivity checker for all 6 model families (both dsh routes and Native CLIs)."""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from thf.cli_driver import NATIVE_TARGETS, run_native_cli_task  # noqa: E402
from thf.config import load_model_registry  # noqa: E402
from thf.dsh_driver import run_dsh_task  # noqa: E402

PROBE_PROMPT = "Reply with exactly one word: PONG"


def test_dsh(alias: str, timeout: int) -> tuple[bool, str]:
    reg = load_model_registry()
    model = reg[alias]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ws = root / "ws"
        ws.mkdir()
        res = run_dsh_task(
            model=model,
            ablation_level="L5_near_free",
            task_id="ping",
            prompt=PROBE_PROMPT,
            workspace_dir=ws,
            run_dir=root / "run",
            timeout_s=timeout,
        )
        ok = res.exit_code == 0 and not res.error_message and bool(res.final_text.strip())
        detail = res.final_text.strip()[:80] if ok else (res.error_message or f"rc={res.exit_code}")[:140]
        return ok, f"{res.elapsed_s:.1f}s | {detail}"


def test_cli(target_alias: str, timeout: int) -> tuple[bool, str]:
    target = NATIVE_TARGETS[target_alias]
    if not shutil.which(target.cli):
        return False, f"CLI `{target.cli}` not installed"
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ws = root / "ws"
        ws.mkdir()
        meta = run_native_cli_task(
            target=target,
            task_id="ping",
            prompt=PROBE_PROMPT,
            workspace_dir=ws,
            run_dir=root / "run",
            timeout_s=timeout,
        )
        txt = str(meta.get("final_text") or "").strip()
        ok = meta.get("exit_code") == 0 and bool(txt)
        err_snip = ""
        if not ok:
            stderr_p = root / "run" / "stderr.log"
            stdout_p = root / "run" / "events.ndjson"
            s_err = stderr_p.read_text(encoding="utf-8", errors="replace").strip()
            s_out = stdout_p.read_text(encoding="utf-8", errors="replace").strip()
            err_snip = (s_err or s_out)[-240:].replace("\n", " | ")
        detail = txt[:80] if ok else (err_snip or f"rc={meta.get('exit_code')}")
        return ok, f"{meta.get('elapsed_s', 0):.1f}s | {detail}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Check connectivity across dsh routes and native CLIs")
    parser.add_argument("--dsh", type=str, default="deepseek-v4-flash,claude-haiku-4-5")
    parser.add_argument("--cli", type=str, default="claude-cli-haiku-minimal,codex-cli-gpt-full,kimi-cli-k3-full,qwen-cli-full")
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()

    print("=== 1. Unified dsh Routes (for L0-L5 Controlled Ablations) ===")
    for alias in [x.strip() for x in args.dsh.split(",") if x.strip()]:
        ok, msg = test_dsh(alias, args.timeout)
        print(f"  [{'OK' if ok else 'FAIL':4s}] dsh:{alias:<22s} | {msg}", flush=True)

    print("\n=== 2. Native 1st-Party CLIs (1st-Party Baselines & Cross-Harness Check) ===")
    for alias in [x.strip() for x in args.cli.split(",") if x.strip()]:
        ok, msg = test_cli(alias, args.timeout)
        print(f"  [{'OK' if ok else 'FAIL':4s}] cli:{alias:<22s} | {msg}", flush=True)


if __name__ == "__main__":
    main()

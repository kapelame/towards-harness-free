"""Subprocess driver for running DeepSeek Harness (dsh) under controlled ablation patches."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .config import DSH_CONFIG_DIR, ModelSpec, get_ablation_patch, load_dotenv


@dataclass
class DshRunResult:
    model_alias: str
    model_family: str
    model_tier: str
    provider: str
    model_id: str
    ablation_level: str
    task_id: str
    exit_code: int
    timed_out: bool
    elapsed_s: float
    session_id: Optional[str]
    final_text: str
    error_message: Optional[str]
    run_dir: str
    session_jsonl_path: Optional[str]


def _find_session_jsonl(dsh_home: Path, session_id: Optional[str]) -> Optional[Path]:
    sessions_root = dsh_home / "sessions"
    if not sessions_root.exists():
        return None
    if session_id:
        matches = list(sessions_root.rglob(f"{session_id}/session*.jsonl"))
        if matches:
            return matches[0]
    all_logs = sorted(sessions_root.rglob("session*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return all_logs[0] if all_logs else None


def run_dsh_task(
    *,
    model: ModelSpec,
    ablation_level: str,
    task_id: str,
    prompt: str,
    workspace_dir: Path,
    run_dir: Path,
    timeout_s: int = 300,
    extra_patches: Optional[List[Path]] = None,
    extra_env: Optional[Dict[str, str]] = None,
    dsh_bin: str = "dsh",
) -> DshRunResult:
    """Execute one isolated `dsh headless --json` run and archive all logs."""
    run_dir.mkdir(parents=True, exist_ok=True)
    dsh_home = run_dir / "dsh_home"
    dsh_home.mkdir(parents=True, exist_ok=True)

    base_patch = DSH_CONFIG_DIR / "experiment_base.patch.yml"
    prov_patch = DSH_CONFIG_DIR / "providers.patch.yml"
    ablation_patch = get_ablation_patch(ablation_level)

    cmd: List[str] = [
        dsh_bin,
        "headless",
        "--patch", str(base_patch),
        "--patch", str(prov_patch),
        "--patch", str(ablation_patch),
    ]
    for p in extra_patches or []:
        cmd.extend(["--patch", str(p)])

    cmd.extend([
        "--json",
        "--permission-mode", "danger-full-access",
        "--approval-policy", "never",
        prompt,
    ])

    env = os.environ.copy()
    env.update(load_dotenv())
    if extra_env:
        env.update(extra_env)
    env["DSH_HOME"] = str(dsh_home.resolve())
    env["DSH_TELEMETRY_DISABLED"] = "1"
    env["THF_PROVIDER"] = model.provider
    env["THF_MODEL"] = model.model_id

    t0 = time.monotonic()
    timed_out = False
    stdout_text = ""
    stderr_text = ""
    exit_code = -1

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workspace_dir.resolve()),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        stdout_text = proc.stdout or ""
        stderr_text = proc.stderr or ""
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout_text = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr_text = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        exit_code = 124

    elapsed_s = round(time.monotonic() - t0, 3)

    (run_dir / "events.ndjson").write_text(stdout_text, encoding="utf-8")
    (run_dir / "stderr.log").write_text(stderr_text, encoding="utf-8")

    session_id: Optional[str] = None
    final_text = ""
    error_message: Optional[str] = None

    for line in stdout_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type")
        if etype == "session" and ev.get("sessionId"):
            session_id = str(ev["sessionId"])
        elif etype == "final":
            final_text = str(ev.get("text") or "")
            reason = ev.get("reason") or {}
            if isinstance(reason, dict) and reason.get("kind") == "error":
                err = reason.get("error") or {}
                error_message = str(err.get("message") or err)
        elif etype == "error":
            error_message = str(ev.get("message") or ev)

    src_jsonl = _find_session_jsonl(dsh_home, session_id)
    archived_jsonl: Optional[Path] = None
    if src_jsonl and src_jsonl.exists():
        archived_jsonl = run_dir / "session.v4.jsonl"
        shutil.copy2(src_jsonl, archived_jsonl)

    result = DshRunResult(
        model_alias=model.alias,
        model_family=model.family,
        model_tier=model.tier,
        provider=model.provider,
        model_id=model.model_id,
        ablation_level=ablation_level,
        task_id=task_id,
        exit_code=exit_code,
        timed_out=timed_out,
        elapsed_s=elapsed_s,
        session_id=session_id,
        final_text=final_text,
        error_message=error_message,
        run_dir=str(run_dir),
        session_jsonl_path=str(archived_jsonl) if archived_jsonl else None,
    )
    (run_dir / "run_meta.json").write_text(
        json.dumps(asdict(result), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result

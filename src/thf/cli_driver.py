"""Unified Native CLI Driver for 1st-Party Agent Harnesses.

Connects locally installed & authenticated CLIs into the exact same evaluation
and reporting pipeline as `dsh_driver.py`:
  - claude  (Claude Code: full 1st-party + `--bare --tools Bash` minimal ablation)
  - codex   (OpenAI Codex CLI: `codex exec --json`)
  - kimi    (Kimi Code CLI: `kimi --auto --output-format stream-json`)
  - qwen    (Qwen Code CLI: `qwen -y` full + `--bare` minimal)
  - gemini  (Gemini CLI: ready once installed)
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .config import load_dotenv


@dataclass
class NativeCliTarget:
    alias: str
    cli: str          # claude | codex | kimi | qwen | gemini
    family: str
    tier: str
    model_id: str
    mode: str         # native_full | native_minimal


NATIVE_TARGETS: Dict[str, NativeCliTarget] = {
    # Claude Code CLI
    "claude-cli-opus-full": NativeCliTarget(
        alias="claude-cli-opus-full", cli="claude", family="claude", tier="flagship",
        model_id="claude-opus-4-7-thinking-medium", mode="native_full",
    ),
    "claude-cli-opus-minimal": NativeCliTarget(
        alias="claude-cli-opus-minimal", cli="claude", family="claude", tier="flagship",
        model_id="claude-opus-4-7-thinking-medium", mode="native_minimal",
    ),
    "claude-cli-haiku-full": NativeCliTarget(
        alias="claude-cli-haiku-full", cli="claude", family="claude", tier="fast",
        model_id="claude-haiku-4-5-20251001", mode="native_full",
    ),
    "claude-cli-haiku-minimal": NativeCliTarget(
        alias="claude-cli-haiku-minimal", cli="claude", family="claude", tier="fast",
        model_id="claude-haiku-4-5-20251001", mode="native_minimal",
    ),
    # OpenAI Codex CLI (accessible slugs from ~/.codex/models_cache.json)
    "codex-cli-gpt-full": NativeCliTarget(
        alias="codex-cli-gpt-full", cli="codex", family="gpt", tier="flagship",
        model_id="gpt-5.6-sol", mode="native_full",
    ),
    "codex-cli-gpt-mini": NativeCliTarget(
        alias="codex-cli-gpt-mini", cli="codex", family="gpt", tier="fast",
        model_id="gpt-5.6-luna", mode="native_full",
    ),
    # Kimi Code CLI
    "kimi-cli-k3-full": NativeCliTarget(
        alias="kimi-cli-k3-full", cli="kimi", family="kimi", tier="flagship",
        model_id="kimi-code/k3", mode="native_full",
    ),
    "kimi-cli-k27-full": NativeCliTarget(
        alias="kimi-cli-k27-full", cli="kimi", family="kimi", tier="mid",
        model_id="kimi-code/kimi-for-coding", mode="native_full",
    ),
    # Qwen Code CLI
    "qwen-cli-full": NativeCliTarget(
        alias="qwen-cli-full", cli="qwen", family="qwen", tier="flagship",
        model_id="", mode="native_full",
    ),
    "qwen-cli-minimal": NativeCliTarget(
        alias="qwen-cli-minimal", cli="qwen", family="qwen", tier="flagship",
        model_id="", mode="native_minimal",
    ),
    # Gemini CLI (once installed)
    "gemini-cli-full": NativeCliTarget(
        alias="gemini-cli-full", cli="gemini", family="gemini", tier="flagship",
        model_id="", mode="native_full",
    ),
}


def build_native_cli_cmd(target: NativeCliTarget, prompt: str) -> List[str]:
    if target.cli == "claude":
        cmd = [
            "claude", "-p",
            "--output-format", "stream-json",
            "--verbose",
            "--permission-mode", "bypassPermissions",
            "--model", target.model_id,
        ]
        if target.mode == "native_minimal":
            cmd.extend([
                "--bare",
                "--tools", "Bash",
                "--disable-slash-commands",
                "--strict-mcp-config",
                "--system-prompt", "You are a helpful assistant solving tasks in a local workspace.",
            ])
        cmd.append(prompt)
        return cmd

    if target.cli == "codex":
        cmd = [
            "codex", "exec",
            "--json",
            "--skip-git-repo-check",
            "--dangerously-bypass-approvals-and-sandbox",
        ]
        if target.model_id:
            cmd.extend(["-m", target.model_id])
        cmd.append(prompt)
        return cmd

    if target.cli == "kimi":
        cmd = [
            "kimi",
            "--output-format", "stream-json",
        ]
        if target.model_id:
            cmd.extend(["-m", target.model_id])
        cmd.extend(["-p", prompt])
        return cmd

    if target.cli == "qwen":
        cmd = ["qwen", "-y"]
        if target.model_id:
            cmd.extend(["-m", target.model_id])
        if target.mode == "native_minimal":
            cmd.extend([
                "--bare",
                "--system-prompt", "You are a helpful assistant solving tasks in a local workspace.",
            ])
        cmd.extend(["-p", prompt])
        return cmd

    if target.cli == "gemini":
        cmd = ["gemini", "--yolo"]
        if target.model_id:
            cmd.extend(["-m", target.model_id])
        cmd.extend(["-p", prompt])
        return cmd

    raise ValueError(f"Unsupported native CLI: {target.cli}")


def _parse_stream_stats(cli: str, stdout_text: str) -> Dict[str, object]:
    """Best-effort extraction of tokens, tool calls, and final text from CLI JSON streams."""
    in_tok = 0
    out_tok = 0
    tool_calls = 0
    final_text = ""

    for line in stdout_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue

        # Claude stream-json
        if cli == "claude":
            if ev.get("type") == "result":
                final_text = str(ev.get("result") or "")
                u = ev.get("usage") or {}
                in_tok = int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0)
                out_tok = int(u.get("output_tokens") or 0)
            elif ev.get("type") == "assistant":
                msg = ev.get("message") or {}
                for b in (msg.get("content") or []):
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        tool_calls += 1

        # Codex exec --json
        elif cli == "codex":
            if ev.get("type") == "turn.completed":
                u = ev.get("usage") or {}
                in_tok += int(u.get("input_tokens") or 0)
                out_tok += int(u.get("output_tokens") or 0)
            elif ev.get("type") == "item.completed":
                item = ev.get("item") or {}
                itype = item.get("type", "")
                if itype in ("command_execution", "mcp_tool_call", "function_call"):
                    tool_calls += 1
                elif itype == "agent_message":
                    final_text = str(item.get("text") or final_text)

        # Kimi stream-json
        elif cli == "kimi":
            u = ev.get("usage") or (ev.get("message") or {}).get("usage") or {}
            if isinstance(u, dict) and (u.get("input_tokens") or u.get("prompt_tokens")):
                in_tok += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
                out_tok += int(u.get("output_tokens") or u.get("completion_tokens") or 0)
            if ev.get("role") == "assistant":
                content = ev.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict):
                            if part.get("type") == "text" and part.get("text"):
                                final_text = str(part["text"])
                            elif part.get("type") in ("tool_call", "tool_use"):
                                tool_calls += 1
                elif isinstance(content, str) and content:
                    final_text = content
                if ev.get("tool_calls"):
                    tool_calls += len(ev["tool_calls"])

    if not final_text and stdout_text.strip():
        final_text = stdout_text.strip()[-1000:]

    return {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
        "n_tool_calls": tool_calls,
        "final_text": final_text,
    }


def run_native_cli_task(
    *,
    target: NativeCliTarget,
    task_id: str,
    prompt: str,
    workspace_dir: Path,
    run_dir: Path,
    timeout_s: int = 300,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_native_cli_cmd(target, prompt)

    env = os.environ.copy()
    # Native CLIs use their own native subscription/OAuth configs by default;
    # avoid clobbering them with custom proxy vars from .env unless explicitly passed.
    if extra_env:
        env.update(extra_env)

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

    stats = _parse_stream_stats(target.cli, stdout_text)
    meta = {
        "model_alias": target.alias,
        "model_family": target.family,
        "model_tier": target.tier,
        "provider": f"native-{target.cli}",
        "model_id": target.model_id,
        "ablation_level": target.mode,
        "task_id": task_id,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "elapsed_s": elapsed_s,
        "cmd": cmd[:-1] + ["<prompt>"],
        **stats,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta

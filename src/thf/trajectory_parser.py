"""Trajectory parser for DeepSeek Harness session.v4.jsonl & headless events.

Extracts the 5 NeurIPS empirical analysis dimensions:
  1. Exact harness footprint (system prompt chars, tool schema chars, exposed tool count)
  2. Token / cost / turn / wall-clock efficiency
  3. Tool distribution & Harness Tax (errors, retries, compactions)
  4. Emergent self-scaffolding behaviors in shell commands (RQ4)
  5. Failure mode taxonomy
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import ModelSpec

# Regex detectors for emergent self-scaffolding behaviors inside bash commands
RE_EMERGENT_SEARCH = re.compile(r"\b(rg|ripgrep|grep|egrep|fgrep|find|fd|ag)\b")
RE_EMERGENT_BATCH_EDIT = re.compile(
    r"(python3?\s+-c|python3?\s+<<|sed\s+-i|awk\b|perl\s+-[pi]|cat\s*<<|tee\s+)"
)
RE_EMERGENT_SCRATCHPAD = re.compile(
    r"(>\s*[\w./-]*(notes?|plan|todo|scratch|memo|state|summary)[\w.-]*\.(md|txt|json)|/tmp/[\w.-]+)"
)
RE_EMERGENT_OUTPUT_BUDGET = re.compile(r"\|\s*(head|tail|wc\s+-l|cut|awk|sed\s+-n)\b")
RE_NONZERO_EXIT = re.compile(r"\[exit code:\s*([1-9]\d*)\]")


@dataclass
class TrajectoryMetrics:
    task_id: str
    model_alias: str
    model_family: str
    model_tier: str
    ablation_level: str
    passed: Optional[bool]
    elapsed_s: float
    timed_out: bool
    # 1. Harness footprint
    system_prompt_chars: int = 0
    tool_schema_chars: int = 0
    n_tools_exposed: int = 0
    exposed_tools: List[str] = field(default_factory=list)
    # 2. Execution & token efficiency
    n_turns: int = 0
    n_steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    # 3. Tool usage & Harness Tax
    n_tool_calls: int = 0
    n_tool_errors: int = 0
    n_compactions: int = 0
    n_retries: int = 0
    harness_tax_ratio: float = 0.0
    tool_counts: Dict[str, int] = field(default_factory=dict)
    # 4. Emergent self-scaffolding (RQ4)
    emergent_search_calls: int = 0
    emergent_batch_edit_calls: int = 0
    emergent_scratchpad_calls: int = 0
    emergent_output_budget_calls: int = 0
    # 5. Failure taxonomy
    failure_category: str = "none"
    error_message: Optional[str] = None


def _extract_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):
        return "\n".join(_extract_text(x) for x in obj)
    if isinstance(obj, dict):
        if "text" in obj and isinstance(obj["text"], str):
            return obj["text"]
        if "content" in obj:
            return _extract_text(obj["content"])
        if "message" in obj:
            return _extract_text(obj["message"])
    return ""


def _walk_usage(obj: Any) -> Dict[str, int]:
    """Recursively look for token usage dictionaries in session events."""
    found = {"in": 0, "out": 0, "cache": 0, "reason": 0, "total": 0}
    if not isinstance(obj, dict):
        return found
    if "usage" in obj and isinstance(obj["usage"], dict):
        u = obj["usage"]
        found["in"] += int(u.get("inputTokens") or u.get("promptTokens") or u.get("input_tokens") or u.get("input") or 0)
        found["out"] += int(u.get("outputTokens") or u.get("completionTokens") or u.get("output_tokens") or u.get("output") or 0)
        found["cache"] += int(u.get("cacheReadInputTokens") or u.get("cacheReadTokens") or u.get("cache_read_tokens") or u.get("cacheRead") or 0)
        found["reason"] += int(u.get("reasoningTokens") or u.get("reasoning_tokens") or 0)
        found["total"] += int(u.get("totalTokens") or u.get("total_tokens") or 0)
        return found
    for v in obj.values():
        if isinstance(v, dict):
            sub = _walk_usage(v)
            for k in found:
                found[k] += sub[k]
    return found


def parse_trajectory(
    *,
    run_meta: Dict[str, Any],
    model: Optional[ModelSpec] = None,
    passed: Optional[bool] = None,
) -> TrajectoryMetrics:
    metrics = TrajectoryMetrics(
        task_id=str(run_meta.get("task_id", "")),
        model_alias=str(run_meta.get("model_alias", "")),
        model_family=str(run_meta.get("model_family", "")),
        model_tier=str(run_meta.get("model_tier", "")),
        ablation_level=str(run_meta.get("ablation_level", "")),
        passed=passed,
        elapsed_s=float(run_meta.get("elapsed_s", 0.0)),
        timed_out=bool(run_meta.get("timed_out", False)),
        error_message=run_meta.get("error_message"),
    )

    tool_counts: Counter[str] = Counter()
    bash_commands: List[str] = []

    jsonl_path_str = run_meta.get("session_jsonl_path")
    jsonl_path = Path(jsonl_path_str) if jsonl_path_str else None

    if jsonl_path and jsonl_path.exists():
        for raw_line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                ev = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            etype = str(ev.get("type") or "")
            data = ev.get("data") or {}
            if not isinstance(data, dict):
                continue

            if etype == "system/message" and metrics.system_prompt_chars == 0:
                metrics.system_prompt_chars = len(_extract_text(data))

            elif etype == "request/header" and metrics.n_tools_exposed == 0:
                hdr = data.get("header") or {}
                tools = hdr.get("tools") or []
                if isinstance(tools, list):
                    metrics.exposed_tools = [str(t.get("name", "?")) for t in tools if isinstance(t, dict)]
                    metrics.n_tools_exposed = len(metrics.exposed_tools)
                    metrics.tool_schema_chars = len(json.dumps(tools))

            elif etype == "turn/start":
                metrics.n_turns += 1

            elif etype == "step/start":
                metrics.n_steps += 1

            elif etype == "llm/retry":
                metrics.n_retries += 1

            elif "compaction" in etype or etype.startswith("compact/"):
                metrics.n_compactions += 1

            elif etype in ("assistant/message", "assistant/attempt", "step/end"):
                u = _walk_usage(data)
                metrics.input_tokens += u["in"]
                metrics.output_tokens += u["out"]
                metrics.cache_read_tokens += u["cache"]
                metrics.reasoning_tokens += u["reason"]
                metrics.total_tokens += u["total"]

                # Parse tool calls inside assistant/message content blocks
                msg = data.get("message") if isinstance(data.get("message"), dict) else data
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list):
                    for block in content:
                        if not isinstance(block, dict):
                            continue
                        btype = str(block.get("type") or "")
                        if btype in ("tool_call", "tool_use", "tool-call", "toolCall"):
                            tname = str(block.get("name") or block.get("toolName") or "unknown")
                            tool_counts[tname] += 1
                            metrics.n_tool_calls += 1
                            if tname == "bash":
                                args = block.get("arguments") or block.get("input") or ""
                                if isinstance(args, str):
                                    try:
                                        parsed = json.loads(args)
                                        cmd_str = str(parsed.get("command", args)) if isinstance(parsed, dict) else args
                                    except json.JSONDecodeError:
                                        cmd_str = args
                                elif isinstance(args, dict):
                                    cmd_str = str(args.get("command", ""))
                                else:
                                    cmd_str = ""
                                if cmd_str:
                                    bash_commands.append(cmd_str)

            elif etype in ("tool/result", "tool/message", "user/message"):
                # Detect tool execution errors or non-zero bash exit codes
                txt = _extract_text(data)
                is_err = bool(data.get("isError") or data.get("error"))
                if is_err or RE_NONZERO_EXIT.search(txt):
                    metrics.n_tool_errors += 1

    # Fallback total tokens & cost computation
    if metrics.total_tokens == 0:
        metrics.total_tokens = metrics.input_tokens + metrics.output_tokens
    if model:
        metrics.estimated_cost_usd = round(
            (metrics.input_tokens / 1_000_000.0) * model.price_in_per_1m
            + (metrics.output_tokens / 1_000_000.0) * model.price_out_per_1m,
            6,
        )

    metrics.tool_counts = dict(tool_counts)
    denom = max(metrics.n_tool_calls + metrics.n_retries, 1)
    metrics.harness_tax_ratio = round((metrics.n_tool_errors + metrics.n_retries) / denom, 4)

    # Emergent self-scaffolding counts across bash invocations
    for cmd in bash_commands:
        if RE_EMERGENT_SEARCH.search(cmd):
            metrics.emergent_search_calls += 1
        if RE_EMERGENT_BATCH_EDIT.search(cmd):
            metrics.emergent_batch_edit_calls += 1
        if RE_EMERGENT_SCRATCHPAD.search(cmd):
            metrics.emergent_scratchpad_calls += 1
        if RE_EMERGENT_OUTPUT_BUDGET.search(cmd):
            metrics.emergent_output_budget_calls += 1

    # Failure taxonomy
    if passed is True:
        metrics.failure_category = "none"
    elif metrics.timed_out:
        metrics.failure_category = "timeout"
    elif metrics.error_message:
        em = metrics.error_message.lower()
        if "context" in em or "token" in em or "too long" in em:
            metrics.failure_category = "context_overflow"
        else:
            metrics.failure_category = "api_or_runtime_error"
    elif metrics.n_tool_errors >= max(5, int(0.6 * max(metrics.n_tool_calls, 1))):
        metrics.failure_category = "tool_thrashing"
    elif passed is False:
        metrics.failure_category = "wrong_solution"
    else:
        metrics.failure_category = "unverified"

    return metrics


def metrics_to_dict(m: TrajectoryMetrics) -> Dict[str, Any]:
    return asdict(m)

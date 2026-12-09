"""Harbor / Containerized Benchmark Adapter for DeepSeek Harness (dsh).

Provides command builders to run our exact L0-L5 & LOO dsh ablation patches inside
Harbor-managed containers (Terminal-Bench 2.0, SWE-bench Verified/Pro, etc.) and
parse exported session.v4.jsonl trajectories through `thf.trajectory_parser`.
"""
from __future__ import annotations

import shlex
from pathlib import Path
from typing import Dict, List

from .config import DSH_CONFIG_DIR, ModelSpec, get_ablation_patch


def build_container_dsh_command(
    *,
    model: ModelSpec,
    ablation_level: str,
    instruction: str,
    container_patch_root: str = "/thf/configs/dsh",
    dsh_home: str = "/tmp/dsh_home",
) -> str:
    """Return a shell command to run inside a Harbor task container."""
    # Validate local existence first
    _ = get_ablation_patch(ablation_level)
    base = f"{container_patch_root}/experiment_base.patch.yml"
    prov = f"{container_patch_root}/providers.patch.yml"
    abl = f"{container_patch_root}/ablations/{ablation_level}.yml"

    env_prefix = " ".join([
        f"DSH_HOME={shlex.quote(dsh_home)}",
        "DSH_TELEMETRY_DISABLED=1",
        f"THF_PROVIDER={shlex.quote(model.provider)}",
        f"THF_MODEL={shlex.quote(model.model_id)}",
    ])
    cmd = (
        f"{env_prefix} dsh headless "
        f"--patch {shlex.quote(base)} "
        f"--patch {shlex.quote(prov)} "
        f"--patch {shlex.quote(abl)} "
        f"--json --permission-mode danger-full-access --approval-policy never "
        f"{shlex.quote(instruction)}"
    )
    return cmd


def get_mount_spec() -> Dict[str, str]:
    """Host -> Container read-only mount mapping for our dsh ablation patches."""
    return {str(DSH_CONFIG_DIR.resolve()): "/thf/configs/dsh"}


def list_recommended_harbor_suites() -> List[Dict[str, str]]:
    """Recommended 4-axis NeurIPS benchmark suite compatible with Harbor / dsh."""
    return [
        {
            "axis": "Axis 1: Open Terminal & System Engineering",
            "benchmark": "terminal-bench@2.0",
            "why": "High task heterogeneity where rigid coding harnesses often underperform minimal bash loops.",
        },
        {
            "axis": "Axis 2: Repository-Level Software Engineering",
            "benchmark": "swebench-pro (or swebench-verified stratified)",
            "why": "Tests specialized file-edit/search tools vs. pure Bash + emergent scripting on real repos.",
        },
        {
            "axis": "Axis 3: Long-Horizon & Context Pressure",
            "benchmark": "terminal-bench-science / long-horizon subset",
            "why": "Stress-tests compaction-basic, tool-result-pruner, and spill-policy vs. native long context.",
        },
        {
            "axis": "Axis 4: Strict Policy & State Constraints",
            "benchmark": "tau2-bench (telecom / retail)",
            "why": "Identifies the irreducible harness boundary where removing guardrails/rules causes compliance drops.",
        },
    ]

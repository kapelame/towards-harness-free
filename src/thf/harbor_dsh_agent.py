"""Harbor 0.28+ Custom Installed Agent for Towards Harness-Free (dsh L0-L5 ablations).

Usage with Harbor CLI:
  PYTHONPATH=/Users/kape/towards-harness-free/src \\
  harbor run \\
    --dataset terminal-bench-sample@2.0 \\
    --agent thf.harbor_dsh_agent:DshAblationAgent \\
    --model deepseek-official/deepseek-v4-flash \\
    --ak ablation_level=L4_shell_only
"""
from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any, override

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from thf.config import DSH_CONFIG_DIR, get_ablation_patch, load_dotenv
from thf.trajectory_parser import metrics_to_dict, parse_trajectory


class DshAblationAgent(BaseInstalledAgent):
    """Runs DeepSeek Harness (`dsh headless`) under a controlled L0-L5/LOO patch."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        ablation_level: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.ablation_level = ablation_level or os.environ.get("THF_ABLATION_LEVEL", "L0_full")
        # Validate patch exists on host right away
        self._ablation_patch_path = get_ablation_patch(self.ablation_level)

    @staticmethod
    @override
    def name() -> str:
        return "dsh-ablation"

    @override
    def get_version_command(self) -> str | None:
        return "DSH_HOME=/tmp/dsh_ver PATH=/tmp/dsh-bin:/opt/dsh-runtime:/usr/local/bin:$PATH dsh --version"

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        """Instant host-mounted dsh setup (Singularity HPC) with standalone uv fallback (Docker)."""
        install_cmd = (
            "set -e; "
            "if [ -x /opt/dsh-runtime/deepseek-harness-sdk-runtime-linux-x64 ]; then "
            "  mkdir -p /tmp/dsh-bin; "
            "  ln -sf /opt/dsh-runtime/deepseek-harness-sdk-runtime-linux-x64 /tmp/dsh-bin/dsh; "
            "  ln -sf /opt/dsh-runtime/deepseek-harness-sdk-runtime-linux-x64 /usr/local/bin/dsh 2>/dev/null || true; "
            "  DSH_HOME=/tmp/dsh_ver /tmp/dsh-bin/dsh --version; "
            "  exit 0; "
            "fi; "
            "export PATH=\"$HOME/.local/bin:/root/.local/bin:/usr/local/bin:$PATH\"; "
            "if command -v dsh >/dev/null 2>&1; then DSH_HOME=/tmp/dsh_ver dsh --version; exit 0; fi; "
            "if ! command -v uv >/dev/null 2>&1; then "
            "  if ! command -v curl >/dev/null 2>&1; then "
            "    if command -v apt-get >/dev/null 2>&1; then apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates >/dev/null; "
            "    elif command -v apk >/dev/null 2>&1; then apk add --no-cache curl ca-certificates >/dev/null; "
            "    elif command -v dnf >/dev/null 2>&1; then dnf install -y -q curl ca-certificates >/dev/null; "
            "    elif command -v yum >/dev/null 2>&1; then yum install -y -q curl ca-certificates >/dev/null; fi; "
            "  fi; "
            "  curl -LsSf https://astral.sh/uv/install.sh | sh; "
            "  export PATH=\"$HOME/.local/bin:/root/.local/bin:$PATH\"; "
            "fi; "
            "uv venv /opt/dsh-venv --python 3.12 && "
            "uv pip install --python /opt/dsh-venv/bin/python deepseek-harness-sdk && "
            "ln -sf /opt/dsh-venv/bin/dsh /usr/local/bin/dsh && "
            "DSH_HOME=/tmp/dsh_ver dsh --version"
        )
        await self.exec_as_agent(environment, command=install_cmd)

    @override
    async def configure(self, environment: BaseEnvironment) -> None:
        """Upload our controlled dsh base, provider, and ablation YAML patches."""
        await self.exec_as_agent(
            environment,
            command="mkdir -p /installed-agent/patches /logs/agent/dsh_home && chmod -R 777 /installed-agent/patches /logs/agent/dsh_home",
        )
        # In containers, point credentials away from missing host ~/.dsh and keep local Ollama reachable
        base_txt = (DSH_CONFIG_DIR / "experiment_base.patch.yml").read_text(encoding="utf-8")
        # Disable credentials file inside container (env vars supply keys directly)
        base_txt = base_txt.replace("disabled: false", "disabled: true")
        await self._upload_config_text(
            environment,
            content=base_txt,
            remote_path="/installed-agent/patches/experiment_base.patch.yml",
            filename="experiment_base.patch.yml",
        )
        await environment.upload_file(
            DSH_CONFIG_DIR / "providers.patch.yml",
            "/installed-agent/patches/providers.patch.yml",
        )
        await environment.upload_file(
            self._ablation_patch_path,
            f"/installed-agent/patches/{self.ablation_level}.yml",
        )

    def _split_provider_model(self) -> tuple[str, str]:
        raw = self.model_name or "deepseek-official/deepseek-v4-flash"
        if "/" in raw:
            prov, mid = raw.split("/", 1)
            return prov, mid
        return "deepseek-official", raw

    @with_prompt_template
    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        provider, model_id = self._split_provider_model()
        dotenv = load_dotenv()
        env: dict[str, str] = {
            "DSH_HOME": "/logs/agent/dsh_home",
            "DSH_TELEMETRY_DISABLED": "1",
            "THF_PROVIDER": provider,
            "THF_MODEL": model_id,
            "OLLAMA_BASE_URL": os.environ.get("THF_OLLAMA_BASE_URL", "http://host.docker.internal:11434/v1"),
            "VLLM_BASE_URL": os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            "PATH": "/tmp/dsh-bin:/opt/dsh-runtime:/root/.local/bin:/usr/local/bin:/usr/bin:/bin",
        }
        # Forward only relevant API key env vars from host env / .env
        for key in (
            "DEEPSEEK_API_KEY",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_CUSTOM_HEADER_KEY",
            "ANTHROPIC_CUSTOM_HEADER_VALUE",
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "GEMINI_API_KEY",
            "MOONSHOT_API_KEY",
            "KIMI_API_KEY",
            "QWEN_API_KEY",
            "QWEN_TOKEN_PLAN_CN_API_KEY",
            "OPENROUTER_API_KEY",
        ):
            val = os.environ.get(key) or dotenv.get(key)
            if val:
                env[key] = val

        cmd = (
            "if [ -f /opt/thf-ca.crt ]; then export SSL_CERT_FILE=/opt/thf-ca.crt NODE_EXTRA_CA_CERTS=/opt/thf-ca.crt; "
            "elif [ -f /etc/ssl/certs/ca-certificates.crt ]; then export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt; fi; "
            "dsh headless "
            "--patch /installed-agent/patches/experiment_base.patch.yml "
            "--patch /installed-agent/patches/providers.patch.yml "
            f"--patch /installed-agent/patches/{shlex.quote(self.ablation_level)}.yml "
            "--json --permission-mode danger-full-access --approval-policy never "
            f"{shlex.quote(instruction)} "
            "> /logs/agent/events.ndjson 2> /logs/agent/stderr.log"
        )
        await self.exec_as_agent(environment, command=cmd, env=env)
        self.populate_context_post_run(context)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        provider, model_id = self._split_provider_model()
        dsh_home = self.logs_dir / "dsh_home"
        session_logs = sorted(dsh_home.rglob("session*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        run_meta = {
            "task_id": self.logs_dir.parent.name,
            "model_alias": f"{provider}/{model_id}",
            "model_family": provider.split("-")[0],
            "model_tier": "harbor",
            "ablation_level": self.ablation_level,
            "elapsed_s": 0.0,
            "timed_out": False,
            "session_jsonl_path": str(session_logs[0]) if session_logs else None,
        }
        metrics = parse_trajectory(run_meta=run_meta, model=None, passed=None)
        context.n_input_tokens = metrics.input_tokens
        context.n_output_tokens = metrics.output_tokens
        context.n_cache_tokens = metrics.cache_read_tokens
        (self.logs_dir / "thf_metrics.json").write_text(
            json.dumps(metrics_to_dict(metrics), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

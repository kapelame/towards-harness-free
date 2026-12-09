"""NYU HPC Singularity Environment for Harbor 0.28+.

Subclasses Harbor's official `SingularityEnvironment` with three HPC adaptations
for clusters without `/etc/subuid` fakeroot mappings (like NYU Cloud Bursting):
  1. Uses unprivileged `--userns` instead of `--fakeroot` so Singularity-CE 4.5
     mounts `.sif` images via FUSE cleanly with writable `/app` tmpfs.
  2. Read-only bind-mounts a pre-built host `/opt/harbor-server` venv (with
     `uvicorn` + `fastapi`) + standalone CPython, and symlinks `/usr/bin/python3`
     if missing — cutting container bootstrap from ~45s to <0.5s with zero root.
  3. Read-only bind-mounts the pre-installed host `deepseek-harness-runtime`
     directory to `/opt/dsh-runtime:ro`, cutting `dsh` install from ~30s to 0.05s.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from harbor.environments.singularity.singularity import SingularityEnvironment

DEFAULT_DSH_RUNTIME_DIR = "/scratch/xy2537/dsh-host-venv/lib/python3.12/site-packages/deepseek_harness_runtime/runtime"
DEFAULT_HARBOR_VENV_DIR = "/scratch/xy2537/harbor-server-venv"
DEFAULT_PY_BASE_DIR = "/scratch/xy2537/thf-py312"
DEFAULT_HOST_BIN_DIR = "/scratch/xy2537/thf-host-bin"
DEFAULT_HOST_CA_BUNDLE = "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem"


class NyuSingularityEnvironment(SingularityEnvironment):
    """Unprivileged `--userns` + zero-install pre-mounted host server, `dsh`, and `uv/uvx`."""

    async def _start_server(self) -> None:
        orig_exec = asyncio.create_subprocess_exec
        rt_dir = os.environ.get("THF_DSH_RUNTIME_DIR", DEFAULT_DSH_RUNTIME_DIR)
        hv_dir = os.environ.get("THF_HARBOR_VENV_DIR", DEFAULT_HARBOR_VENV_DIR)
        py_dir = os.environ.get("THF_PY_BASE_DIR", DEFAULT_PY_BASE_DIR)
        bin_dir = os.environ.get("THF_HOST_BIN_DIR", DEFAULT_HOST_BIN_DIR)
        has_rt = bool(rt_dir and Path(rt_dir).is_dir())
        has_hv = bool(hv_dir and Path(hv_dir).is_dir())
        has_py = bool(py_dir and Path(py_dir).is_dir())
        has_bin = bool(bin_dir and Path(bin_dir).is_dir())

        async def _patched_exec(*args: Any, **kwargs: Any) -> Any:
            if args and str(args[0]) == "singularity" and len(args) > 1 and str(args[1]) == "exec":
                # Use host directory overlay + workdir inside _staging_dir (10GB+ instead of 64MB tmpfs!)
                ovl_dir = self._staging_dir / "ovl"
                work_dir = self._staging_dir / "work"
                ovl_dir.mkdir(parents=True, exist_ok=True)
                work_dir.mkdir(parents=True, exist_ok=True)

                new_args: list[Any] = []
                for a in args:
                    if a == "--fakeroot":
                        new_args.append("--userns")
                    elif a == "--writable-tmpfs":
                        new_args.extend(["--overlay", str(ovl_dir), "-W", str(work_dir)])
                    elif a == 'exec /staging/bootstrap.sh "$@"':
                        # Fast zero-root bootstrap using pre-mounted /opt/harbor-server + /opt/thf-bin (uv/uvx)
                        new_args.append(
                            'export WORKDIR="${1:-/app}"; shift; '
                            'export HARBOR_STAGING="/staging/env_files"; '
                            'export HARBOR_PYTHON="/opt/harbor-server/bin/python3"; '
                            'export TMUX_TMPDIR="/tmp/.runtime-tmux"; '
                            'export PATH="/opt/thf-bin:/tmp/dsh-bin:/opt/dsh-runtime:$PATH"; '
                            'if [ -f /opt/thf-ca.crt ]; then export SSL_CERT_FILE=/opt/thf-ca.crt NODE_EXTRA_CA_CERTS=/opt/thf-ca.crt; fi; '
                            'mkdir -p "$WORKDIR" "$TMUX_TMPDIR" "$HOME/.local/bin" /root/.local/bin 2>/dev/null || true; '
                            'printf "export PATH=/opt/thf-bin:\\$PATH\\nexport SSL_CERT_FILE=/opt/thf-ca.crt\\n" > "$HOME/.local/bin/env" 2>/dev/null || true; '
                            'printf "export PATH=/opt/thf-bin:\\$PATH\\nexport SSL_CERT_FILE=/opt/thf-ca.crt\\n" > /root/.local/bin/env 2>/dev/null || true; '
                            'if [ -f "$HARBOR_STAGING/setup.sh" ]; then source "$HARBOR_STAGING/setup.sh"; fi; '
                            'exec "$HARBOR_PYTHON" "$@"'
                        )
                    else:
                        new_args.append(a)

                extra_binds: list[str] = []
                if has_rt:
                    extra_binds.extend(["-B", f"{rt_dir}:/opt/dsh-runtime:ro"])
                if has_hv:
                    extra_binds.extend(["-B", f"{hv_dir}:/opt/harbor-server:ro"])
                if has_py:
                    extra_binds.extend(["-B", f"{py_dir}:/opt/thf-py312:ro"])
                if has_bin:
                    extra_binds.extend(["-B", f"{bin_dir}:/opt/thf-bin:ro"])
                if Path(DEFAULT_HOST_CA_BUNDLE).is_file():
                    extra_binds.extend(["-B", f"{DEFAULT_HOST_CA_BUNDLE}:/opt/thf-ca.crt:ro"])
                # Restore host DNS & hosts stripped by Harbor's default `--no-mount bind-paths`
                if Path("/etc/resolv.conf").is_file():
                    extra_binds.extend(["-B", "/etc/resolv.conf:/etc/resolv.conf:ro"])
                if Path("/etc/hosts").is_file():
                    extra_binds.extend(["-B", "/etc/hosts:/etc/hosts:ro"])

                if extra_binds:
                    sif_str = str(self._sif_path)
                    try:
                        idx = new_args.index(sif_str)
                        new_args[idx:idx] = extra_binds
                    except ValueError:
                        new_args[2:2] = extra_binds
                return await orig_exec(*new_args, **kwargs)
            return await orig_exec(*args, **kwargs)

        asyncio.create_subprocess_exec = _patched_exec  # type: ignore[assignment]
        try:
            await super()._start_server()
        finally:
            asyncio.create_subprocess_exec = orig_exec  # type: ignore[assignment]

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> Any:
        # Inside unprivileged --userns, UID is the host user (already owns tmpfs overlay),
        # so suppress `su root` switches that would prompt for a password.
        return await super().exec(
            command=command,
            cwd=cwd,
            env=env,
            timeout_sec=timeout_sec,
            user=None,
        )

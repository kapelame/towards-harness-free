"""Configuration, .env loading, and model registry helpers (zero external deps)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIGS_DIR = ROOT_DIR / "configs"
DSH_CONFIG_DIR = CONFIGS_DIR / "dsh"
ABLATIONS_DIR = DSH_CONFIG_DIR / "ablations"


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    family: str
    tier: str
    provider: str
    model_id: str
    context_window: int
    price_in_per_1m: float
    price_out_per_1m: float


def load_dotenv(env_path: Optional[Path] = None) -> Dict[str, str]:
    """Parse key=value pairs from .env without mutating global os.environ."""
    path = env_path or (ROOT_DIR / ".env")
    loaded: Dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            v = v[1:-1]
        if k and v:
            loaded[k] = v
    return loaded


def _parse_models_yaml_stdlib(text: str) -> Dict[str, Dict[str, object]]:
    """Minimal indentation parser for configs/models.yaml (avoids requiring PyYAML)."""
    models: Dict[str, Dict[str, object]] = {}
    in_models = False
    current_alias: Optional[str] = None
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent == 0 and stripped == "models:":
            in_models = True
            continue
        if not in_models:
            continue
        if indent == 2 and stripped.endswith(":"):
            current_alias = stripped[:-1].strip()
            models[current_alias] = {}
        elif indent == 4 and current_alias and ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if re.fullmatch(r"-?\d+", v):
                models[current_alias][k] = int(v)
            elif re.fullmatch(r"-?\d+\.\d+", v):
                models[current_alias][k] = float(v)
            else:
                models[current_alias][k] = v
    return models


def load_model_registry(path: Optional[Path] = None) -> Dict[str, ModelSpec]:
    cfg_path = path or (CONFIGS_DIR / "models.yaml")
    text = cfg_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        raw = (yaml.safe_load(text) or {}).get("models", {})
    except ImportError:
        raw = _parse_models_yaml_stdlib(text)

    out: Dict[str, ModelSpec] = {}
    for alias, item in raw.items():
        out[alias] = ModelSpec(
            alias=alias,
            family=str(item["family"]),
            tier=str(item["tier"]),
            provider=str(item["provider"]),
            model_id=str(item["model_id"]),
            context_window=int(item.get("context_window", 200000)),
            price_in_per_1m=float(item.get("price_in_per_1m", 0.0)),
            price_out_per_1m=float(item.get("price_out_per_1m", 0.0)),
        )
    return out


def list_ablation_levels() -> List[str]:
    return sorted(p.stem for p in ABLATIONS_DIR.glob("*.yml"))


def get_ablation_patch(level: str) -> Path:
    p = ABLATIONS_DIR / f"{level}.yml"
    if not p.exists():
        raise FileNotFoundError(f"Unknown ablation level '{level}'. Available: {list_ablation_levels()}")
    return p

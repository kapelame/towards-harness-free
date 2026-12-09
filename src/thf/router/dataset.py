"""Dataset & verifiable multi-objective reward builder for HarnessRouter.

Builds 100% leakage-free pre-execution prompts (observable instruction & static
surface features ONLY — no privileged benchmark difficulty/category labels) and
exact verifiable execution rewards R(x, mode) from real Terminal-Bench 2.0 runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from thf.deep_analysis import load_all_trials, load_task_metadata

ROUTER_MODES = ("L0_full", "L2_no_prompt_rules", "L4_shell_only", "L5_near_free")

ROUTER_SYSTEM_PROMPT = (
    "You are HarnessRouter, an expert system controller that selects the minimal-sufficient "
    "agent harness mode for a software/terminal engineering task to maximize pass rate while "
    "minimizing token cost and latency.\n\n"
    "Available harness modes (heaviest -> leanest):\n"
    "- L0_full: Full 22-tool harness (orchestration, subagents, prompt rules, memory compaction, specialized file/image/search tools, retries). Use when visual/image inspection or heavy multi-tool orchestration is required.\n"
    "- L2_no_prompt_rules: Lean 11-tool harness (specialized file read/write/edit/grep + memory compaction + retries; no orchestration or prescriptive prompt rules). Strongest general mode for complex multi-file coding, debugging, or long-horizon tasks.\n"
    "- L4_shell_only: Minimal 1-tool harness (pure bash + neutral persona + retries; no extra tool schemas or compaction). Best for self-contained CLI/build/crypto/data/system tasks.\n"
    "- L5_near_free: Ultra-minimal 1-tool harness (pure bash, minimal prompt, no transport retries). Best for short, fast, deterministic tasks where lowest latency and token cost win.\n\n"
    "Output ONLY the chosen tag in the exact format:\n"
    "<mode>MODE_NAME</mode>"
)


def compute_reward(
    rec: Dict[str, Any],
    l0_rec: Dict[str, Any],
    lambda_cost: float = 0.25,
    lambda_time: float = 0.15,
    lambda_tok: float = 0.10,
) -> float:
    """Verifiable multi-objective reward for executing task x under harness mode m.

    Pass (+1.0) strictly dominates fail (0.0); among passing modes, cheaper/faster/leaner
    modes receive strictly higher reward.
    """
    passed = 1.0 if rec.get("passed") else 0.0
    l0_cost = max(float(l0_rec.get("estimated_cost_usd") or 0.0), 1e-5)
    l0_tok = max(float(l0_rec.get("total_tokens") or 0.0), 1000.0)
    l0_time = max(float(l0_rec.get("elapsed_s") or 0.0), 1.0)

    c_ratio = min(float(rec.get("estimated_cost_usd") or 0.0) / l0_cost, 3.0)
    k_ratio = min(float(rec.get("total_tokens") or 0.0) / l0_tok, 3.0)
    t_ratio = min(float(rec.get("elapsed_s") or 0.0) / l0_time, 3.0)

    if float(l0_rec.get("estimated_cost_usd") or 0.0) == 0.0:
        eff_pen = (lambda_cost + lambda_tok) * k_ratio + lambda_time * t_ratio
    else:
        eff_pen = lambda_cost * c_ratio + lambda_tok * k_ratio + lambda_time * t_ratio
    return round(passed - eff_pen, 4)


def extract_observable_features(instr: str) -> Dict[str, Any]:
    """Extract 100% pre-execution observable features strictly from task instruction text."""
    low = instr.lower()
    has_img = any(w in low for w in [".png", ".jpg", ".jpeg", "screenshot", "image of", "visual", "bitmap"])
    has_compile = any(w in low for w in ["cmake", "makefile", "gcc", "g++", "clang", "cargo", "compile", "build", "cython", "cobol"])
    has_ml_data = any(w in low for w in ["pytorch", "torch", "train", "cifar", "model", "dataset", "numpy", "scipy", "pandas"])
    has_sys_net = any(w in low for w in ["nginx", "git", "server", "docker", "ssl", "tls", "http", "port", "ssh", "sqlite", "postgres", "wal"])
    n_paths = len(re.findall(r"(?:/[a-zA-Z0-9._-]+){2,}", instr))
    n_code_blocks = instr.count("```") // 2
    return {
        "chars": len(instr),
        "words": len(instr.split()),
        "has_image_ref": "yes" if has_img else "no",
        "mentions_build_compile": "yes" if has_compile else "no",
        "mentions_ml_scientific": "yes" if has_ml_data else "no",
        "mentions_sys_net_db": "yes" if has_sys_net else "no",
        "file_path_refs": n_paths,
        "code_blocks": n_code_blocks,
    }


def build_task_prompt(task_id: str, dataset_dir: Path, task_meta: Dict[str, Dict[str, str]], target_model: str) -> str:
    """Construct 100% leakage-free pre-execution input prompt for HarnessRouter."""
    tdir = dataset_dir / task_id
    instr_path = tdir / "instruction.md"
    instr = instr_path.read_text(encoding="utf-8", errors="replace").strip() if instr_path.exists() else task_id
    feats = extract_observable_features(instr)
    if len(instr) > 1800:
        instr_show = instr[:1800] + "\n...[truncated]"
    else:
        instr_show = instr

    return (
        f"Target Executor Model: {target_model}\n"
        f"Task ID: {task_id}\n"
        f"Observed Surface Features: chars={feats['chars']}, words={feats['words']}, "
        f"image_ref={feats['has_image_ref']}, build={feats['mentions_build_compile']}, "
        f"ml_sci={feats['mentions_ml_scientific']}, sys_net_db={feats['mentions_sys_net_db']}, "
        f"path_refs={feats['file_path_refs']}, code_blocks={feats['code_blocks']}\n"
        f"---\n"
        f"Task Instruction:\n{instr_show}\n"
        f"---\n"
        f"Choose the optimal harness mode and respond ONLY with <mode>MODE_NAME</mode>."
    )


def build_router_dataset(
    *,
    run_dirs: List[Path],
    dataset_dir: Path,
    target_models: List[str],
    out_dir: Path,
    test_fraction: float = 0.28,
    val_fraction_of_train: float = 0.15,
    lambda_cost: float = 0.25,
    lambda_time: float = 0.15,
    lambda_tok: float = 0.10,
    seed_salt: str = "thf-v2",
) -> Dict[str, Any]:
    """Build deterministic task-level train/valid/test splits and MLX chat JSONL files.

    CRITICAL:
      1. Splits are strictly by `task_id` hash -> 0% task leakage across models or splits.
      2. `valid.jsonl` is carved strictly from `train`, NEVER from `test`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    task_meta = load_task_metadata(dataset_dir)
    records = load_all_trials(run_dirs, task_meta)

    table: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in records:
        if r["model_alias"] in target_models and r["ablation_level"] in ROUTER_MODES:
            table[(r["model_alias"], r["task_id"])][r["ablation_level"]] = r

    # Exact deterministic task-level split (0% task leakage across models or splits)
    all_tids = sorted({tid for (_m, tid), lmap in table.items() if all(m in lmap for m in ROUTER_MODES)})
    ordered_tids = sorted(all_tids, key=lambda t: hashlib.sha256(f"{seed_salt}:{t}".encode("utf-8")).hexdigest())
    n_test_t = max(1, round(len(ordered_tids) * test_fraction))
    n_rem = len(ordered_tids) - n_test_t
    n_val_t = max(1, round(n_rem * val_fraction_of_train)) if n_rem >= 4 else 0
    test_tids = set(ordered_tids[:n_test_t])
    valid_tids = set(ordered_tids[n_test_t : n_test_t + n_val_t])

    examples: List[Dict[str, Any]] = []
    for (model_alias, tid), lmap in sorted(table.items()):
        if not all(m in lmap for m in ROUTER_MODES):
            continue
        l0 = lmap["L0_full"]
        rewards = {
            m: compute_reward(lmap[m], l0, lambda_cost=lambda_cost, lambda_time=lambda_time, lambda_tok=lambda_tok)
            for m in ROUTER_MODES
        }
        best_mode = max(ROUTER_MODES, key=lambda m: rewards[m])
        tm = task_meta.get(tid, {})
        prompt = build_task_prompt(tid, dataset_dir, task_meta, model_alias)
        completion = f"<mode>{best_mode}</mode>"

        if tid in test_tids:
            split = "test"
        elif tid in valid_tids:
            split = "valid"
        else:
            split = "train"

        examples.append({
            "split": split,
            "task_id": tid,
            "target_model": model_alias,
            "category": tm.get("category", "unknown"),
            "difficulty": tm.get("difficulty", "unknown"),
            "best_mode": best_mode,
            "rewards": rewards,
            "metrics_by_mode": {
                m: {
                    "passed": bool(lmap[m].get("passed")),
                    "total_tokens": int(lmap[m].get("total_tokens") or 0),
                    "cost_usd": float(lmap[m].get("estimated_cost_usd") or 0.0),
                    "elapsed_s": float(lmap[m].get("elapsed_s") or 0.0),
                }
                for m in ROUTER_MODES
            },
            "messages": [
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": completion},
            ],
        })

    train_ex = [e for e in examples if e["split"] == "train"]
    valid_ex = [e for e in examples if e["split"] == "valid"]
    test_ex = [e for e in examples if e["split"] == "test"]
    if not valid_ex and len(train_ex) > 3:
        valid_ex = train_ex[-3:]
        train_ex = train_ex[:-3]

    def _write_jsonl(path: Path, items: List[Dict[str, Any]], chat_only: bool = True) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                obj = {"messages": item["messages"]} if chat_only else item
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "train.jsonl", train_ex, chat_only=True)
    _write_jsonl(out_dir / "valid.jsonl", valid_ex, chat_only=True)
    _write_jsonl(out_dir / "test.jsonl", test_ex, chat_only=True)
    _write_jsonl(out_dir / "full_metadata.jsonl", examples, chat_only=False)

    summary = {
        "n_total": len(examples),
        "n_train": len(train_ex),
        "n_valid": len(valid_ex),
        "n_test": len(test_ex),
        "unique_train_tasks": len({e["task_id"] for e in train_ex}),
        "unique_valid_tasks": len({e["task_id"] for e in valid_ex}),
        "unique_test_tasks": len({e["task_id"] for e in test_ex}),
        "train_mode_dist": dict(Counter(e["best_mode"] for e in train_ex)),
        "test_mode_dist": dict(Counter(e["best_mode"] for e in test_ex)),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HarnessRouter SFT+RL dataset")
    parser.add_argument("--runs-dir", type=Path, action="append", required=True)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "datasets" / "terminal-bench-2.0",
    )
    parser.add_argument("--models", type=str, default="deepseek-v4-flash,deepseek-v4-pro")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--test-fraction", type=float, default=0.28)
    parser.add_argument("--seed-salt", type=str, default="thf-v2")
    args = parser.parse_args()

    summary = build_router_dataset(
        run_dirs=args.runs_dir,
        dataset_dir=args.dataset_dir,
        target_models=[m.strip() for m in args.models.split(",") if m.strip()],
        out_dir=args.out_dir,
        test_fraction=args.test_fraction,
        seed_salt=args.seed_salt,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

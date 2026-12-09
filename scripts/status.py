#!/usr/bin/env python3
"""Live progress and score board for any Harbor sweep under runs/."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    default_root = Path(__file__).resolve().parents[1] / "runs" / "tb2_core20_main"
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else default_root
    if len(sys.argv) > 2:
        target = int(sys.argv[2])
    elif "rest69" in root.name:
        target = 69
    elif "core20" in root.name:
        target = 20
    elif "all89" in root.name:
        target = 89
    else:
        target = 0
    stats = defaultdict(lambda: {"done": 0, "pass": 0, "exc": 0, "exc_types": [], "tok": 0, "cost": 0.0, "sec": 0.0, "m_cnt": 0})
    for rp in sorted(root.rglob("result.json")):
        try:
            d = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "task_name" not in d:
            continue
        parts = rp.relative_to(root).parts
        key = (parts[0], parts[1])
        s = stats[key]
        s["done"] += 1
        rew = ((d.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        if rew is not None and float(rew) >= 1.0:
            s["pass"] += 1
        exc = (d.get("exception_info") or {}).get("exception_type")
        if exc:
            s["exc"] += 1
            s["exc_types"].append(f"{d['task_name']}:{exc}")
        mp = rp.parent / "metrics.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            s["tok"] += int(m.get("total_tokens", 0))
            s["cost"] += float(m.get("estimated_cost_usd", 0.0))
            s["sec"] += float(m.get("elapsed_s", 0.0))
            s["m_cnt"] += 1

    print(f"{'Model':22s} | {'Level':20s} | {'Done':5s} | {'Pass':12s} | {'Avg Tok':>9s} | {'Cost($)':>7s} | {'Avg(s)':>6s} | Exc")
    print("-" * 112)
    for (m, l), s in sorted(stats.items()):
        dn, ps, ex = s["done"], s["pass"], s["exc"]
        pct = 100.0 * ps / max(dn, 1)
        avg_tok = s["tok"] / max(s["m_cnt"], 1) if s["m_cnt"] else 0
        avg_sec = s["sec"] / max(s["m_cnt"], 1) if s["m_cnt"] else 0
        cost = s["cost"]
        et = s["exc_types"][:3]
        done_str = f"{dn:2d}/{target:<2d}" if target else f"{dn:5d}"
        print(f"{m:22s} | {l:20s} | {done_str} | {ps:2d} ({pct:5.1f}%) | {avg_tok:9.0f} | {cost:7.3f} | {avg_sec:6.1f} | {ex} {et}")


if __name__ == "__main__":
    main()

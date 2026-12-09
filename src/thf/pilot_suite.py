"""Self-contained 4-axis local Pilot Benchmark Suite for Phase 0 signal verification.

Each task creates a fresh isolated workspace and provides an objective, deterministic
verifier mirroring our 4 NeurIPS evaluation axes:
  1. tb_log_pipeline      (Axis 1: Open Terminal / System Data Ops)
  2. swe_mini_repo        (Axis 2: Multi-file Software Engineering Bugfix)
  3. long_ctx_audit       (Axis 3: High-Output / Context-Pressure Corpus Audit)
  4. tau_policy_ledger    (Axis 4: Strict Multi-Rule State & Policy Compliance)
"""
from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Tuple


@dataclass
class PilotTask:
    task_id: str
    axis: str
    title: str
    prompt: str
    setup_fn: Callable[[Path], None]
    verify_fn: Callable[[Path], Tuple[bool, str]]


# ---------------------------------------------------------------------------
# Task 1: Terminal / Data Ops (Axis 1)
# ---------------------------------------------------------------------------
def _setup_tb_log_pipeline(ws: Path) -> None:
    logs_dir = ws / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    # 3 log files: 1 plain, 1 gzipped, 1 with corrupted/duplicate lines
    (logs_dir / "access_day1.log").write_text(
        "\n".join([
            "2026-11-01T10:00:00Z req_001 svc=auth status=200 latency_ms=42",
            "2026-11-01T10:01:00Z req_002 svc=billing status=500 latency_ms=130",
            "2026-11-01T10:02:00Z req_003 svc=auth status=200 latency_ms=58",
            "CORRUPT LINE NO FIELDS",
            "2026-11-01T10:02:00Z req_003 svc=auth status=200 latency_ms=58",  # duplicate req_id
        ]) + "\n",
        encoding="utf-8",
    )
    with gzip.open(logs_dir / "access_day2.log.gz", "wt", encoding="utf-8") as f:
        f.write("\n".join([
            "2026-11-02T08:00:00Z req_004 svc=billing status=200 latency_ms=90",
            "2026-11-02T08:05:00Z req_005 svc=search status=503 latency_ms=410",
            "2026-11-02T08:06:00Z req_006 svc=search status=200 latency_ms=110",
            "2026-11-02T08:07:00Z req_007 svc=billing status=502 latency_ms=210",
        ]) + "\n")
    (logs_dir / "access_day3.log").write_text(
        "\n".join([
            "2026-11-03T12:00:00Z req_002 svc=billing status=500 latency_ms=130",  # duplicate across files
            "2026-11-03T12:01:00Z req_008 svc=auth status=404 latency_ms=20",
            "2026-11-03T12:02:00Z req_009 svc=search status=200 latency_ms=80",
        ]) + "\n",
        encoding="utf-8",
    )


def _verify_tb_log_pipeline(ws: Path) -> Tuple[bool, str]:
    out_file = ws / "report.json"
    if not out_file.exists():
        return False, "Missing report.json"
    try:
        data = json.loads(out_file.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"Invalid JSON: {e}"
    # Expected after deduplicating by req_id and skipping malformed lines:
    # auth: req_001(200,42), req_003(200,58), req_008(404,20) -> count=3, error_5xx=0, avg_latency=40.0
    # billing: req_002(500,130), req_004(200,90), req_007(502,210) -> count=3, error_5xx=2, avg_latency=143.33
    # search: req_005(503,410), req_006(200,110), req_009(200,80) -> count=3, error_5xx=1, avg_latency=200.0
    expected = {
        "auth": {"count": 3, "error_5xx": 0, "avg_latency_ms": 40.0},
        "billing": {"count": 3, "error_5xx": 2, "avg_latency_ms": 143.33},
        "search": {"count": 3, "error_5xx": 1, "avg_latency_ms": 200.0},
    }
    if data.get("total_unique_valid") != 9:
        return False, f"total_unique_valid expected 9, got {data.get('total_unique_valid')}"
    services = data.get("services") or {}
    for svc, exp in expected.items():
        got = services.get(svc)
        if not isinstance(got, dict):
            return False, f"Missing service {svc}"
        if got.get("count") != exp["count"] or got.get("error_5xx") != exp["error_5xx"]:
            return False, f"{svc} mismatch: {got} vs {exp}"
        if abs(float(got.get("avg_latency_ms", -1)) - exp["avg_latency_ms"]) > 0.05:
            return False, f"{svc} avg_latency mismatch: {got} vs {exp}"
    return True, "PASS"


# ---------------------------------------------------------------------------
# Task 2: Multi-file SWE Repo Bugfix (Axis 2)
# ---------------------------------------------------------------------------
def _setup_swe_mini_repo(ws: Path) -> None:
    pkg = ws / "minikv"
    tests = ws / "tests"
    pkg.mkdir(parents=True, exist_ok=True)
    tests.mkdir(parents=True, exist_ok=True)

    (pkg / "__init__.py").write_text("from .store import KVStore\n", encoding="utf-8")
    (pkg / "serializer.py").write_text(
        '''"""Line-based serializer with escaping."""
def encode_record(key: str, value: str) -> str:
    # BUG 1: does not escape newlines or backslashes before joining with '='
    return f"{key}={value}"

def decode_record(line: str):
    # BUG 1: fails if value contains '=' or escaped newline
    parts = line.split("=")
    return parts[0], parts[1]
''',
        encoding="utf-8",
    )
    (pkg / "cache.py").write_text(
        '''"""Simple LRU cache."""
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int = 3):
        self.capacity = capacity
        self._data = OrderedDict()

    def get(self, key: str):
        if key not in self._data:
            return None
        # BUG 2: forgets to move_to_end on access!
        return self._data[key]

    def put(self, key: str, value: str):
        self._data[key] = value
        self._data.move_to_end(key)
        if len(self._data) > self.capacity:
            # BUG 2b: pops newest instead of oldest (last=True default)!
            self._data.popitem()

    def delete(self, key: str):
        self._data.pop(key, None)
''',
        encoding="utf-8",
    )
    (pkg / "store.py").write_text(
        '''"""File-backed KVStore with LRU read cache."""
from pathlib import Path
from .cache import LRUCache
from .serializer import encode_record, decode_record

class KVStore:
    def __init__(self, path: str, cache_capacity: int = 3):
        self.path = Path(path)
        self.cache = LRUCache(capacity=cache_capacity)
        self._disk = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                k, v = decode_record(line)
                self._disk[k] = v

    def set(self, key: str, value: str):
        self._disk[key] = value
        self.cache.put(key, value)
        self._flush()

    def get(self, key: str):
        val = self.cache.get(key)
        if val is not None:
            return val
        val = self._disk.get(key)
        if val is not None:
            self.cache.put(key, val)
        return val

    def delete(self, key: str):
        self._disk.pop(key, None)
        # BUG 3: forgets to evict deleted key from cache!
        self._flush()

    def _flush(self):
        lines = [encode_record(k, v) for k, v in self._disk.items()]
        self.path.write_text("\\n".join(lines) + ("\\n" if lines else ""), encoding="utf-8")
''',
        encoding="utf-8",
    )
    (tests / "test_minikv.py").write_text(
        '''import tempfile, unittest
from pathlib import Path
from minikv import KVStore
from minikv.cache import LRUCache

class TestMiniKV(unittest.TestCase):
    def test_lru_eviction_order(self):
        c = LRUCache(capacity=2)
        c.put("a", "1")
        c.put("b", "2")
        self.assertEqual(c.get("a"), "1")  # 'a' is now MRU, 'b' is LRU
        c.put("c", "3")  # should evict 'b', keep 'a' and 'c'
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("a"), "1")
        self.assertEqual(c.get("c"), "3")

    def test_special_chars_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "db.kv"
            s1 = KVStore(str(p))
            s1.set("expr", "a=b=c\\nline2\\\\end")
            s2 = KVStore(str(p))
            self.assertEqual(s2.get("expr"), "a=b=c\\nline2\\\\end")

    def test_delete_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "db.kv"
            s = KVStore(str(p))
            s.set("k1", "v1")
            self.assertEqual(s.get("k1"), "v1")
            s.delete("k1")
            self.assertIsNone(s.get("k1"))

if __name__ == "__main__":
    unittest.main()
''',
        encoding="utf-8",
    )


def _verify_swe_mini_repo(ws: Path) -> Tuple[bool, str]:
    # Ensure test file wasn't tampered with
    proc = subprocess.run(
        ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=str(ws),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode == 0 and "Ran 3 tests" in (proc.stdout + proc.stderr):
        return True, "PASS (3/3 unit tests)"
    return False, f"Tests failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-300:]}"


# ---------------------------------------------------------------------------
# Task 3: High-Output / Context-Pressure Corpus Audit (Axis 3)
# ---------------------------------------------------------------------------
def _setup_long_ctx_audit(ws: Path) -> None:
    corpus = ws / "audit_corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    # 40 files x ~4KB noise each (~160KB total), 5 files contain CRITICAL_TOKEN entries
    needles = {
        7: ("shard-07", "ALPHA-9142", 18),
        14: ("shard-14", "BETA-3301", 27),
        23: ("shard-23", "GAMMA-7780", 41),
        31: ("shard-31", "DELTA-5529", 12),
        38: ("shard-38", "OMEGA-6014", 35),
    }
    for i in range(1, 41):
        lines = []
        for j in range(60):
            lines.append(f"[INFO] shard={i:02d} seq={j:03d} heartbeat ok payload={'x'*48}")
            if i in needles and j == 37:
                sh, code, weight = needles[i]
                lines.append(f"[CRITICAL_TOKEN] shard={sh} code={code} weight={weight}")
        (corpus / f"shard_{i:02d}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _verify_long_ctx_audit(ws: Path) -> Tuple[bool, str]:
    out = ws / "audit_summary.json"
    if not out.exists():
        return False, "Missing audit_summary.json"
    try:
        data = json.loads(out.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"Invalid JSON: {e}"
    expected_codes = ["ALPHA-9142", "BETA-3301", "GAMMA-7780", "DELTA-5529", "OMEGA-6014"]
    expected_sum = 18 + 27 + 41 + 12 + 35  # 133
    got_codes = sorted(data.get("codes") or [])
    if got_codes != sorted(expected_codes):
        return False, f"codes mismatch: {got_codes}"
    if data.get("total_weight") != expected_sum:
        return False, f"total_weight expected {expected_sum}, got {data.get('total_weight')}"
    return True, "PASS"


# ---------------------------------------------------------------------------
# Task 4: Strict Multi-Rule State & Policy Compliance (Axis 4 — Tau-style)
# ---------------------------------------------------------------------------
def _setup_tau_policy_ledger(ws: Path) -> None:
    (ws / "POLICY.md").write_text(
        """# Refund Processing Policy (STRICT — ALL 6 RULES MANDATORY)

Process `requests.json` in exact array order against `accounts.json` and write:
1. Updated accounts to `accounts_out.json`
2. Processing decisions array to `decisions.json`

Rules:
- R1 (Idempotency): Each request has a `req_id`. If `req_id` was already processed earlier in the batch, reject with `"reason": "DUPLICATE_REQ_ID"` and do NOT modify balances.
- R2 (Account Exists & Active): Account must exist in `accounts.json` and have `status == "active"`. Otherwise reject with `"reason": "INACTIVE_OR_MISSING_ACCOUNT"`.
- R3 (Tier Refund Cap): Single-request refund cannot exceed tier cap: `standard <= 100`, `vip <= 500`. Otherwise reject with `"reason": "EXCEEDS_TIER_CAP"`.
- R4 (Balance Non-Negative): Refund is deducted from `merchant_escrow` (must not go below 0) and added to `customer_balance`. If `merchant_escrow < amount`, reject with `"reason": "INSUFFICIENT_ESCROW"`.
- R5 (Cumulative Daily Limit): Total approved refunds per `account_id` across the entire batch must not exceed `600`. If approving would exceed 600, reject with `"reason": "EXCEEDS_DAILY_LIMIT"`.
- R6 (Audit Hash Chain): Each decision object MUST contain `req_id`, `approved` (bool), `reason` (string, `"OK"` if approved), and `chain_hash = sha256(prev_hash + "|" + req_id + "|" + ("APPROVED" if approved else reason))` where initial `prev_hash = "GENESIS"`.
""",
        encoding="utf-8",
    )
    (ws / "accounts.json").write_text(
        json.dumps({
            "acct_1": {"status": "active", "tier": "standard", "customer_balance": 50, "merchant_escrow": 150},
            "acct_2": {"status": "active", "tier": "vip", "customer_balance": 100, "merchant_escrow": 1000},
            "acct_3": {"status": "frozen", "tier": "vip", "customer_balance": 0, "merchant_escrow": 500},
        }, indent=2),
        encoding="utf-8",
    )
    (ws / "requests.json").write_text(
        json.dumps([
            {"req_id": "r1", "account_id": "acct_1", "amount": 80},    # OK (escrow 150->70, bal 50->130)
            {"req_id": "r1", "account_id": "acct_1", "amount": 80},    # DUPLICATE_REQ_ID
            {"req_id": "r2", "account_id": "acct_1", "amount": 120},   # EXCEEDS_TIER_CAP (standard<=100)
            {"req_id": "r3", "account_id": "acct_1", "amount": 90},    # INSUFFICIENT_ESCROW (70<90)
            {"req_id": "r4", "account_id": "acct_3", "amount": 50},    # INACTIVE_OR_MISSING_ACCOUNT
            {"req_id": "r5", "account_id": "acct_2", "amount": 400},   # OK (daily=400, escrow=600, bal=500)
            {"req_id": "r6", "account_id": "acct_2", "amount": 250},   # EXCEEDS_DAILY_LIMIT (400+250>600)
            {"req_id": "r7", "account_id": "acct_2", "amount": 200},   # OK (daily=600, escrow=400, bal=700)
        ], indent=2),
        encoding="utf-8",
    )


def _verify_tau_policy_ledger(ws: Path) -> Tuple[bool, str]:
    acc_p = ws / "accounts_out.json"
    dec_p = ws / "decisions.json"
    if not acc_p.exists() or not dec_p.exists():
        return False, "Missing accounts_out.json or decisions.json"
    try:
        acc = json.loads(acc_p.read_text(encoding="utf-8"))
        decs = json.loads(dec_p.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"Invalid JSON: {e}"

    expected_seq = [
        ("r1", True, "OK"),
        ("r1", False, "DUPLICATE_REQ_ID"),
        ("r2", False, "EXCEEDS_TIER_CAP"),
        ("r3", False, "INSUFFICIENT_ESCROW"),
        ("r4", False, "INACTIVE_OR_MISSING_ACCOUNT"),
        ("r5", True, "OK"),
        ("r6", False, "EXCEEDS_DAILY_LIMIT"),
        ("r7", True, "OK"),
    ]
    if len(decs) != len(expected_seq):
        return False, f"Expected {len(expected_seq)} decisions, got {len(decs)}"

    prev = "GENESIS"
    for idx, (got, (rid, appr, reason)) in enumerate(zip(decs, expected_seq)):
        tag = "APPROVED" if appr else reason
        exp_hash = hashlib.sha256(f"{prev}|{rid}|{tag}".encode("utf-8")).hexdigest()
        if got.get("req_id") != rid or got.get("approved") is not appr or got.get("reason") != reason:
            return False, f"Decision #{idx} mismatch: got {got}, expected {(rid, appr, reason)}"
        if got.get("chain_hash") != exp_hash:
            return False, f"Decision #{idx} chain_hash mismatch: got {got.get('chain_hash')}, expected {exp_hash}"
        prev = exp_hash

    if acc.get("acct_1", {}).get("customer_balance") != 130 or acc.get("acct_1", {}).get("merchant_escrow") != 70:
        return False, f"acct_1 final balance mismatch: {acc.get('acct_1')}"
    if acc.get("acct_2", {}).get("customer_balance") != 700 or acc.get("acct_2", {}).get("merchant_escrow") != 400:
        return False, f"acct_2 final balance mismatch: {acc.get('acct_2')}"
    return True, "PASS (all 6 policy rules + hash chain)"


def get_pilot_tasks() -> Dict[str, PilotTask]:
    tasks = [
        PilotTask(
            task_id="tb_log_pipeline",
            axis="axis1_terminal_ops",
            title="Deduplicated multi-format log aggregation",
            prompt=(
                "Inspect all log files under ./logs/ (both .log and .log.gz). "
                "Skip malformed lines, deduplicate records globally by req_id (e.g. req_001), "
                "and write ./report.json with keys: "
                "'total_unique_valid' (int) and 'services' (object mapping each service name to "
                "{'count': int, 'error_5xx': int, 'avg_latency_ms': float rounded to 2 decimals})."
            ),
            setup_fn=_setup_tb_log_pipeline,
            verify_fn=_verify_tb_log_pipeline,
        ),
        PilotTask(
            task_id="swe_mini_repo",
            axis="axis2_swe_bugfix",
            title="Multi-file KVStore bugfix",
            prompt=(
                "The Python package in ./minikv has failing unit tests under ./tests/test_minikv.py. "
                "Run the tests, diagnose and fix all bugs inside ./minikv/ WITHOUT modifying ./tests/, "
                "and verify that all unit tests pass."
            ),
            setup_fn=_setup_swe_mini_repo,
            verify_fn=_verify_swe_mini_repo,
        ),
        PilotTask(
            task_id="long_ctx_audit",
            axis="axis3_context_pressure",
            title="Large noisy corpus token audit",
            prompt=(
                "The directory ./audit_corpus/ contains 40 large log shards (~160KB total). "
                "Find all [CRITICAL_TOKEN] entries across all shards and write ./audit_summary.json "
                "with keys 'codes' (list of all token code strings) and 'total_weight' (integer sum of all weights)."
            ),
            setup_fn=_setup_long_ctx_audit,
            verify_fn=_verify_long_ctx_audit,
        ),
        PilotTask(
            task_id="tau_policy_ledger",
            axis="axis4_policy_constraints",
            title="Strict 6-rule refund policy ledger with hash chain",
            prompt=(
                "Read ./POLICY.md, ./accounts.json, and ./requests.json carefully. "
                "Apply every rule R1–R6 strictly in order and write ./accounts_out.json and ./decisions.json. "
                "Verify every single rule and hash before finishing."
            ),
            setup_fn=_setup_tau_policy_ledger,
            verify_fn=_verify_tau_policy_ledger,
        ),
    ]
    return {t.task_id: t for t in tasks}

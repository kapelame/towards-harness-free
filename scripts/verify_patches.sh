#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_PATCH="$ROOT_DIR/configs/dsh/experiment_base.patch.yml"
PROV_PATCH="$ROOT_DIR/configs/dsh/providers.patch.yml"
TMP_HOME="$ROOT_DIR/.dsh_homes/verify_tmp"
mkdir -p "$TMP_HOME"

echo "Verifying all dsh ablation patches against $(dsh --version)..."
PASS=0
FAIL=0

for patch in "$ROOT_DIR"/configs/dsh/ablations/*.yml; do
  name="$(basename "$patch" .yml)"
  if DSH_HOME="$TMP_HOME" dsh headless \
      --patch "$BASE_PATCH" \
      --patch "$PROV_PATCH" \
      --patch "$patch" \
      --dump-config >/dev/null 2>"$TMP_HOME/${name}.err"; then
    enabled_tools=$(DSH_HOME="$TMP_HOME" dsh headless \
      --patch "$BASE_PATCH" \
      --patch "$PROV_PATCH" \
      --patch "$patch" \
      --dump-config | python3 -c '
import sys, re
text = sys.stdin.read()
blocks = re.split(r"(?m)^- id:\s*", text)[1:]
watch = {"compaction-basic","tool-result-pruner","spill-policy","repeat-tool-reminder","plan-mode","subagent","llm-retry","timeout-policy","agent-instructions"}
enabled = []
for b in blocks:
    lines = b.splitlines()
    pid = lines[0].strip().strip("\x27\"")
    disabled = any(re.match(r"^\s+disabled:\s*true\b", l) for l in lines[1:])
    if not disabled and (pid.startswith("tool-") or pid in watch):
        enabled.append(pid)
print(", ".join(enabled))
')
    printf "  [OK]   %-24s | active key plugins: %s\n" "$name" "$enabled_tools"
    PASS=$((PASS + 1))
  else
    printf "  [FAIL] %-24s\n" "$name"
    cat "$TMP_HOME/${name}.err"
    FAIL=$((FAIL + 1))
  fi
done

echo "Done: $PASS passed, $FAIL failed."
exit "$FAIL"

"""Compare real-checkpoint support results (scripts/support_real.py output dir) with docs/bench/support/real_*.json, cell by cell.
A regression is a cell that was `ok` and is not any more, or a cell that was `ran` / `refused` and now crashes / is broken.
Usage: python scripts/support_real_diff.py NEW_DIR"""
import glob
import json
import os
import sys

new_dir = sys.argv[1]
ref_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "bench", "support")
rank = {"ok": 3, "ran": 2, "refused": 1}
n_reg = n_better = n_same = n_other = 0
for f in sorted(glob.glob(os.path.join(new_dir, "real_*.json"))):
    b = os.path.basename(f)
    new = json.load(open(f))
    ref_path = os.path.join(ref_dir, b)
    ref = json.load(open(ref_path)) if os.path.exists(ref_path) else {}
    if "load_error" in new or not new.get("ops"):
        print(f"{b}: NOT RUN ({new.get('load_error', 'no ops')[:150]}); committed: {len(ref.get('ops', {}))} ops, load_error={ref.get('load_error', 'none')[:60]!r}")
        continue
    ro, no = ref.get("ops", {}), new["ops"]
    reg, better, other = [], [], []
    for op in sorted(set(ro) | set(no)):
        a, c = ro.get(op, {}).get("status"), no.get(op, {}).get("status")
        if a == c:
            n_same += 1
            continue
        if op not in no:
            other.append((op, a, "removed op"))
        elif a is None:
            other.append((op, "-", c))
        elif a == "ok" and c != "ok" or (a in ("ran", "refused") and c in ("crash", "broken", "check_error")):
            reg.append((op, a, c, str(no[op].get("error") or no[op].get("identity") or no[op].get("leak"))[:200]))
        elif rank.get(c, 0) > rank.get(a, 0):
            better.append((op, a, c))
        else:
            other.append((op, a, c))
    n_reg += len(reg); n_better += len(better); n_other += len(other)
    print(f"{b}: {len(no)} ops; regressions {len(reg)}, better {len(better)}, other changes {len(other)}")
    for r in reg:
        print("   REGRESSION", r)
    for r in better:
        print("   better", r)
    for r in other:
        print("   other", r)
print(f"TOTAL cells equal {n_same}, regressions {n_reg}, better {n_better}, other {n_other}")

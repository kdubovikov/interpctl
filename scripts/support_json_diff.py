"""Full diff (every field but timings) of regenerated support JSONs (scripts/support_diff.py --out DIR) against docs/bench/support/mock_*.json."""
import glob
import json
import os
import sys

d = sys.argv[1]
ref_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "bench", "support")
for f in sorted(glob.glob(os.path.join(d, "mock_*.json"))):
    new, ref = json.load(open(f))["ops"], json.load(open(os.path.join(ref_dir, os.path.basename(f))))["ops"]
    n = 0
    for op in sorted(set(ref) | set(new)):
        a, b = dict(ref.get(op, {})), dict(new.get(op, {}))
        for x in (a, b):
            x.pop("secs", None)
            x.pop("op", None)
        if a != b:
            n += 1
            print(f"{os.path.basename(f)} {op}\n    committed {str(a)[:260]}\n    now       {str(b)[:260]}")
    print(f"{os.path.basename(f)}: {n} of {len(set(ref) | set(new))} ops differ (timings ignored)")

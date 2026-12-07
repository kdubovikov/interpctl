"""Regenerate the support-harness results for the laptop families and diff them with docs/bench/support/mock_<family>.json
(statuses; also the identity detail text when --detail). tests/test_lab_support.py stops at the first crash, so this reports every
difference. Usage: PYTHONPATH=src python scripts/support_diff.py [family ...] [--out DIR]"""
import json
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
from interpctl import support  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
if out:
    args = [a for a in args if a != str(out)]
DATA = Path(__file__).resolve().parents[1] / "docs" / "bench" / "support"
fams = args or [f for f, (_, need) in support.FAMILIES.items() if not need]
bad = 0
for fam in fams:
    e = support.engine_for(fam, tempfile.mkdtemp())
    res = support.run_all(e)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"mock_{fam}.json").write_text(json.dumps(res, indent=1, default=str))
    ref = json.loads((DATA / f"mock_{fam}.json").read_text())["ops"]
    diff = {op: (ref.get(op, {}).get("status"), r["status"], str(r.get("error") or r.get("identity") or r.get("leak"))[:160])
            for op, r in res["ops"].items() if ref.get(op, {}).get("status") != r["status"]}
    diff |= {op: (ref[op]["status"], None, "missing now") for op in ref if op not in res["ops"]}
    print(f"{fam:18s} ops {len(res['ops'])}  differences vs committed: {len(diff)}", flush=True)
    for op, d in diff.items():
        print(f"    {op}: committed {d[0]} -> now {d[1]}  {d[2]}", flush=True)
    bad += len(diff)
print("TOTAL differences", bad)

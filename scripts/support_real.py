"""Run the lab support harness (src/interpctl/support.py) on real checkpoints (or GPU-only mocks) in-process, one model
after the other, and write <out>/real_<tag>.json per model. Cluster only (never load a real LLM on the laptop):
    sbatch examples/cluster/support.sbatch          (both environments: .venv for HF models, .venv-fla for fla models)
    python scripts/support_real.py --out DIR MODEL [MODEL ...]
Then copy the JSONs into docs/bench/support/ and run scripts/gen_support_matrix.py."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from interpctl import support  # noqa: E402
from interpctl.engine import Engine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ops", default="", help="comma list (default: every op)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for model in a.models:
        tag = support.real_tag(model)
        t0 = time.time()
        print(f"=== {model}", flush=True)
        try:
            e = Engine(model, device=a.device, dtype="float32", workdir=tempfile.mkdtemp(prefix=f"sup_{tag}_"))
        except Exception as x:  # noqa: BLE001
            rec = {"model": model, "load_error": f"{type(x).__name__}: {x}"[:600], "trace": traceback.format_exc()[-1500:]}
            print(rec["load_error"], flush=True)
        else:
            rec = support.run_all(e, a.ops.split(",") if a.ops else None, log=lambda s: print(s, flush=True))
            del e
        rec.update(support.run_stamp(round(time.time() - t0, 1)))
        (out / f"real_{tag}.json").write_text(json.dumps(rec, indent=1))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

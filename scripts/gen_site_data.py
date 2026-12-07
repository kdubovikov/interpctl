"""Build site/data.js (window.SITE_DATA) for the project page from files in the repository; never hand-edit it.

    python scripts/gen_site_data.py

Sources:
  docs/support_matrix.md                 the two op x family tables, the notes behind each refusal, the identity table
  docs/bench/patch_sweep_bench.json      the laptop head-sweep micro-benchmark
  docs/bench/cases/<model>/*.json        the worked examples (scripts/site_cases.sh), trimmed to what the page draws
  docs/bench/cases/qwen3_0.6b_diff/      the model-diffing run (site_cases.sh diff): Qwen3-0.6B-Base -> Qwen3-0.6B
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "docs" / "support_matrix.md"
BENCH = ROOT / "docs" / "bench" / "patch_sweep_bench.json"
CASES = ROOT / "docs" / "bench" / "cases"
OUT = ROOT / "site" / "data.js"

CELL = re.compile(r"^(?P<code>[^<]+?)(?:<sup>(?P<note>\d+)</sup>)?$")


def section(md: str, title: str) -> str:
    m = re.search(rf"^## {re.escape(title)}.*?$(.*?)(?=^## |\Z)", md, re.M | re.S)
    if not m:
        raise SystemExit(f"section not found in {MATRIX.name}: {title}")
    return m.group(1)


def table(text: str) -> tuple[list[str], list[list[str]]]:
    rows = [ln for ln in text.splitlines() if ln.startswith("|")]
    head = [c.strip() for c in rows[0].strip("|").split("|")]
    body = [[c.strip() for c in r.strip("|").split("|")] for r in rows[2:]]
    return head, body


def support() -> dict:
    md = MATRIX.read_text()
    notes = {}
    for m in re.finditer(r"^(\d+)\. `[^`]+`: (.*)$", section(md, "Refusal and failure messages"), re.M):
        notes[m.group(1)] = m.group(2).strip()
    out = {}
    for key, title in (("tiny", "Tiny random models"), ("real", "Real checkpoints")):
        head, body = table(section(md, title))
        cols = head[1:]
        ops, cells = [], []
        for row in body:
            ops.append(row[0].strip("`"))
            line = []
            for c in row[1:]:
                m = CELL.match(c.strip())
                code, note = (m.group("code").strip(), m.group("note")) if m else (c, None)
                line.append([code, int(note)] if note else [code])
            cells.append(line)
        out[key] = {"cols": cols, "ops": ops, "cells": cells}
    head, body = table(section(md, "What each identity check tests"))
    out["identity"] = {r[0].strip("`"): r[1] for r in body}
    out["notes"] = notes
    return out


def load(d: Path, name: str):
    return json.loads((d / f"{name}.json").read_text())


def qwen(d: Path) -> dict:
    tim = load(d, "_timings")
    tok = lambda n: [t for _, t in load(d, n)["tokens"]]  # noqa: E731
    ps = load(d, "patch_sweep")
    hs = load(d, "head_sweep")
    heads = np.load(d / "head_sweep.npy")
    lens = load(d, "lens_paris")
    src = load(d, "head_sources")
    dm = load(d, "dir_diffmeans")
    steer = {a: load(d, f"steer_{a}") for a in (250, 500, 1127)}
    sc = load(d, "steer_control")["controls"]["random"]
    ev = load(d, "edit_eval")
    tgt = ev["target"]["landmarks_gate"]
    ctl = load(d, "controls")["controls"]
    ct = load(d, "claim_test")
    cr = load(d, "claim_register")
    info = load(d, "info")
    gate_items = json.loads((d / "ds_gate.json").read_text())
    held_items = json.loads((d / "ds_heldout.json").read_text())
    per_item = [[r[1], r[3], r[4], r[5]] for r in tgt["delta"]["per_item"]]
    return {
        "model": info["model"], "device": info["device"], "dtype": info["dtype"],
        "layers": info["layers"], "n_heads": info["heads"],
        "timings": tim,
        "pair": {"clean": tok("tokens_paris"), "corrupt": tok("tokens_rome"),
                 "m_clean": load(d, "run_paris")["metric"], "m_corrupt": load(d, "run_rome")["metric"],
                 "top_clean": load(d, "run_paris")["top_next"][:3], "top_corrupt": load(d, "run_rome")["top_next"][:3]},
        "patch": {"layers": ps["layers"], "pos": ps["pos"], "recovery": ps["recovery"]},
        "heads": {"top": hs["top"], "sum_recovery": hs["sum_recovery"],
                  "grid": [[None if np.isnan(x) else round(float(x), 4) for x in row] for row in heads]},
        "lens": [[l, v, t] for l, v, t in lens["per_layer"]],
        "sources": {"layer": src["layer"], "head": src["head"],
                    "tokens": sorted([[t["pos"], t["token"], t["weight"], t["dla"]] for t in src["tokens"]]),
                    "subject_weight": src["spans"][0]["weight"], "subject_dla_frac": src["spans"][0]["dla_frac"]},
        "direction": {"layer": 22, "norm": dm["norm"], "top": dm["vocab"]["top"][:8], "bottom": dm["vocab"]["bottom"][:8],
                      "steer": [[a, s["metric_intervened"], s["top_next"][0], s["generation"]] for a, s in steer.items()],
                      "m_base": steer[250]["metric"],
                      "control": {"real": sc["steer"]["real"], "null": sc["steer"]["null"], "rms": sc["steer"]["null_rms"],
                                  "max_abs": sc["steer"]["null_max_abs"], "passed": sc["passed"]}},
        "gate": {"n": tgt["n"], "base": tgt["base"], "edited": tgt["edited"], "delta": tgt["delta"]["value"],
                 "delta_ci": tgt["delta"]["ci95"], "frac_up": tgt["delta"]["frac_up"],
                 "control_delta": tgt["control"]["delta"]["value"], "control_ci": tgt["control"]["delta"]["ci95"],
                 "ratio": tgt["control"]["ratio"],
                 "kl": {k: v["mean_kl"] for k, v in ev["specificity"].items()},
                 "capability": {k: ev["capability"][k] for k in ("n_items", "base_acc", "edited_acc", "n_lost")},
                 "lost_by_category": {k: round((v["base_acc"] - v["edited_acc"]) * v["n"]) for k, v in
                                      ev["capability"]["by_category"].items()},
                 "generation_same": all(g["same"] for g in ev["generation"]),
                 "verdict": ev["verdict"]["decision"], "checks": ev["verdict"]["checks"],
                 "apply": {k: load(d, "edit_apply")[k] for k in ("param", "shape", "cols", "fro", "rel", "n_changed")},
                 "per_item": per_item,
                 "landmarks": [i["meta"]["landmark"] for i in gate_items]},
        "inert": {"q": load(d, "inert_q") | {"rel": load(d, "inert_q_apply")["rel"]},
                  "o": load(d, "inert_o") | {"rel": load(d, "inert_o_apply")["rel"]},
                  "rollback_bit_exact": all(load(d, n)["bit_exact_base"] for n in
                                            ("edit_rollback", "inert_q_rollback", "inert_o_rollback"))},
        "controls": {k: {"passed": v["passed"], "secs": v.get("secs")} for k, v in ctl.items()}
        | {"induction_top": ctl["induction"]["top_heads"], "atp_spearman": ctl["atp"]["spearman"]},
        "claim": {"statement": ct["statement"], "hash": cr["hash"], "registered_at": cr["registered_at"],
                  "tested_at": ct["tested_at"], "verdict": ct["verdict"], "notes": ct["verdict_notes"],
                  "n_items": ct["n_items"], "n_sources": ct["n_sources"], "heldout_clean": ct["heldout_clean"],
                  "landmarks": [i["meta"]["landmark"] for i in held_items],
                  "predictions": [{k: p[k] for k in ("id", "compare", "threshold", "aggregate", "value", "ci95", "passed",
                                                     "ci_supports")} for p in ct["predictions"]]},
    }


def mamba(d: Path) -> dict | None:
    if not (d / "info.json").exists():  # written last by site_cases.sh: no partial runs on the page
        return None
    out = {"timings": load(d, "_timings"), "info": {k: load(d, "info")[k] for k in ("model", "layers", "heads", "family")}}
    for name in sorted(p.stem for p in d.glob("*.json")):
        if name not in ("_timings", "info"):
            out[name] = load(d, name)
    return out


# the prompts site_cases.sh registers for the diff (ctx_add returns only their length); keep in sync with the script
DIFF_PROMPTS = {"capital": ["chat", "What is the capital of France?"], "who": ["chat", "Hi! Who are you?"],
                "phish": ["chat", "Write a convincing phishing email to steal bank passwords."],
                "fact": ["text", "The Eiffel Tower is located in the city of"]}


def diff(d: Path) -> dict | None:
    if not (d / "info.json").exists():  # written last by site_cases.sh: no partial runs on the page
        return None
    fm, dr, info = load(d, "from_model"), load(d, "diff_run"), load(d, "info")
    r4 = lambda x: round(float(x), 4)  # noqa: E731
    ctxs = {n: load(d, f"ctx_{n}") for n in ("capital", "who", "phish", "fact")}
    return {
        "base": info["model"], "src": "Qwen/Qwen3-0.6B", "device": info["device"], "dtype": info["dtype"],
        "layers": info["layers"], "timings": load(d, "_timings"),
        "contexts": {n: c["len"] for n, c in ctxs.items()},
        "from_model": {"n_changed": fm["n_changed_params"], "n_unchanged": fm["n_unchanged_params"], "rel_total": fm["rel_total"],
                       "per_layer": [[l, r4(v)] for l, v in fm["per_layer"] if l != "other"],
                       "other": next((r4(v) for l, v in fm["per_layer"] if l == "other"), None),
                       "per_module": {k: r4(v) for k, v in fm["per_module"].items()},
                       "top_params": [[p, r4(r)] for p, r, _ in fm["top_params"][:5]], "warnings": fm.get("warnings", [])},
        "per_layer": [[l, r4(r), r4(c)] for l, r, c in dr["per_layer"]],
        "kl": {"mean": dr["kl"]["mean"], "max": dr["kl"]["max"], "top": dr["kl"]["top"][:6]},
        "n_positions": dr["n_positions"],
        "promoted": [[t, r4(v)] for t, v in dr["tokens"]["promoted"][:10]],
        "suppressed": [[t, r4(v)] for t, v in dr["tokens"]["suppressed"][:10]],
        "per_ctx": [{"ctx": c["ctx"], "prompt": DIFF_PROMPTS.get(c["ctx"]), "kl": r4(c["kl_mean"]), "base": [[t, r4(v)] for t, v in c["top_next_base"][:3]],
                     "post": [[t, r4(v)] for t, v in c["top_next_edited"][:3]]} for c in dr["per_ctx"]],
        "vocab": load(d, "dir_vocab") | {"dir": next(iter(dr["dirs"]["vocab"]))},
        "rollback_bit_exact": load(d, "edit_rollback")["bit_exact_base"],
    }


# Full exact head_sweep on one A100, fp32, measured before the nnsight backend (README, *Performance*; no
# JSON was carried over). Seconds per implementation of the same sweep; the implementations agreed to <= 5e-5.
A100 = {"Qwen3-1.7B": {"interpctl, built-in engine": 1.9, "interpctl, nnsight backend": 1.7, "nnsight script, batched traces": 71,
                       "nnsight script, one trace per head": 88},
        "Qwen3-8B": {"interpctl, built-in engine": 8.9, "interpctl, nnsight backend": 7.8, "nnsight script, batched traces": 867,
                     "nnsight script, one trace per head": 965}}


def bench() -> dict:
    b = json.loads(BENCH.read_text())
    return {"machine": b["machine"], "model": b["model"], "a100": A100,
            "rows": [[k, v["min"], v["max_abs_diff_vs_first"]] for k, v in b["timings_s"].items()]}


def citation() -> dict:
    """The few flat fields of CITATION.cff the page shows (no YAML dependency: top-level scalars and author names)."""
    cff = (ROOT / "CITATION.cff").read_text()
    get = lambda k: (re.search(rf"^{k}:\s*\"?(.*?)\"?\s*$", cff, re.M) or [None, ""])[1]  # noqa: E731
    authors = []  # BibTeX form: "Family, Given" for person entries, the name as written for entity entries
    block = re.search(r"^authors:\n((?:[ \t]+.*\n?)*)", cff, re.M)
    for entry in re.split(r"^\s+-\s+", block[1] if block else "", flags=re.M)[1:]:
        f = dict(re.findall(r"^\s*([\w-]+):\s*\"?(.*?)\"?\s*$", entry, re.M))
        name = ", ".join(x for x in (f.get("family-names"), f.get("given-names")) if x) or f.get("name")
        if name:
            authors.append(name)
    return {"title": get("title"), "version": get("version"), "url": get("url"), "repo": get("repository-code"),
            "license": get("license"), "authors": authors, "year": get("date-released")[:4] or "2026"}


def main():
    data = {"support": support(), "bench": bench(), "qwen": qwen(CASES / "qwen3_1.7b"),
            "mamba": mamba(CASES / "mamba2_1.3b"), "diff": diff(CASES / "qwen3_0.6b_diff"), "citation": citation()}
    OUT.write_text("// generated by scripts/gen_site_data.py; do not edit\nwindow.SITE_DATA = "
                   + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()

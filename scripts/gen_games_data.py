"""Build site/games-data.js from the recorded interpctl results in docs/bench/cases/games_qwen3_8b (see scripts/games/).

    python scripts/gen_games_data.py

Every number on site/games.html comes from a JSON file in that directory; nothing here calls the model."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "docs/bench/cases/games_qwen3_8b"
MOVES = ["up", "down", "left", "right"]


def load(name):
    return json.loads((C / name).read_text())


def field(name, ds):
    """{"x,y": {"move": best move, "m": {move: margin of that move over the best other}}}"""
    d, items = load(name), load(ds)
    out = {}
    for i, it in enumerate(items):
        ax, ay = it["meta"]["a"]
        m = {k: round(d[k][i][1], 3) for k in MOVES}
        out[f"{ax},{ay}"] = {"move": max(MOVES, key=lambda k: m[k]), "m": m}
    return out


def teach():
    """Closed-form edit_lstsq results (docs/bench/cases/games_lstsq): per model, base and edited move margins on 10 coin boards."""
    T = ROOT / "docs/bench/cases/games_lstsq"
    summ = json.loads((T / "summary.json").read_text())
    out = {}
    for k, v in summ.items():
        b = json.loads((T / k / "boards.json").read_text())
        fields = {st: {c: {sq: {"move": max(MOVES, key=lambda mv: m[mv]), "m": m} for sq, m in b[st][c].items()}
                       for c in b["coins"]} for st in ("base", "edit")}
        out[k] = {**v, "coins": b["coins"], "held_out": b["held_out"], "fields": fields}
    return out


def main():
    data = {"model": "Qwen/Qwen3-8B", "dtype": "float32"}
    coins = {"f1": load("ds_f1.json")[0]["meta"]["c"], "f2": load("ds_f2.json")[0]["meta"]["c"]}
    data["coins"] = coins
    # policy fields: base, the mirror knob (reflection strength s = 0.5 ... 3), the 90-degree rotation attempt
    fields = {}
    for f in coins:
        fields[f] = {"0": field(f"field_{f}_base.json", f"ds_{f}.json")}
        for s in ["0.5", "1", "1.5", "2", "2.5", "3"]:
            p = C / f"field_{f}_knob_{s}.json"
            if p.exists():
                fields[f][s] = field(p.name, f"ds_{f}.json")
    data["fields"] = fields
    rot = C / "field_f2_rot_1_2.json"
    if rot.exists():
        data["rotation"] = field(rot.name, "ds_f2.json")
    # knob curve on held-out items: s, horizontal accuracy, mean margin, CI, vertical accuracy, vertical margin
    knob = [{"s": 0, "h_acc": 1.0, "h_mean": None, "h_ci": None, "v_acc": 1.0, "v_mean": None}]
    for line in (C / "knob.log").read_text().splitlines():
        m = re.match(r"([\d.]+) ([\d.]+) (-?[\d.]+) (\[.*?\]) ([\d.]+) (-?[\d.]+)", line)
        if m:
            knob.append({"s": float(m[1]), "h_acc": float(m[2]), "h_mean": float(m[3]), "h_ci": json.loads(m[4]),
                         "v_acc": float(m[5]), "v_mean": float(m[6])})
    g = load("gate_mirror4.json")
    t = g["target"].get("h2", g["target"])
    knob[0]["h_mean"], knob[0]["h_ci"] = t["base"]["mean"], t["base"]["ci95"]
    knob[0]["v_mean"] = g["also"][0]["base"]["mean"]
    data["knob"] = knob
    # the gate
    data["gate"] = {
        "base": t["base"], "edited": t["edited"], "delta": {k: t["delta"][k] for k in ("value", "ci95", "frac_up")},
        "n": t["n"],
        "control": {k: t["control"]["delta"][k] for k in ("value", "ci95")}, "ratio": t["control"]["ratio"],
        "vertical": {"base": g["also"][0]["base"]["mean"], "edited": g["also"][0]["edited"]["mean"],
                     "delta": g["also"][0]["delta"]["value"], "ci95": g["also"][0]["delta"]["ci95"], "n": g["also"][0]["n"]},
        "kl": {k: v["mean_kl"] for k, v in g["specificity"].items()},
        "capability": {k: g["capability"][k] for k in ("base_acc", "edited_acc", "n_items")},
        "generation_same": [x["same"] for x in g["generation"]],
        "decision": g["verdict"]["decision"],
        "checks": g["verdict"]["checks"],
    }
    # where the decision lives
    ps = load("patch_sweep_lr.json")
    data["patch"] = {"layers": ps["layers"], "coin_token": [r[0] for r in ps["recovery"]], "decision": [r[1] for r in ps["recovery"]]}
    hs = load("head_sweep_lr.json")
    data["heads_lr"] = {"top": hs["top"], "sum": hs.get("sum_recovery")}
    hu = load("head_sweep_ud.json")
    data["heads_ud"] = {"top": hu["top"], "sum": hu.get("sum_recovery")}
    vocab = {}
    for p in sorted(C.glob("vocab_*.json")):
        v = json.loads(p.read_text())
        vocab[p.stem[6:]] = {"top": v.get("top", [])[:10], "bottom": v.get("bottom", [])[:10]}
    data["vocab"] = vocab
    # leaks into ordinary text
    items, b, m = load("ds_leak.json"), load("base_leak.json")["per_item"], load("mir4_leak.json")["per_item"]
    data["leak"] = [{"prompt": it["text"].split("assistant\n")[1], "right": it["metric"]["a"][0].strip(),
                     "wrong": it["metric"]["b"][0].strip(), "base": x[3], "edited": y[3]} for it, x, y in zip(items, b, m)]
    # explanations
    exp = []
    for i in range(3):
        p = load(f"gen_mirror_why{i}.json") if (C / f"gen_mirror_why{i}.json").exists() else None
        q = load(f"gen_base_why{i}.json")
        exp.append({"base": q.get("text"), "edited": p.get("text") if p else None})
    data["explain"] = exp
    data["explain_setup"] = [[4, 3, 6, 3], [2, 5, 6, 5], [5, 2, 1, 2]]
    # maze side-quest (optional)
    mz = C / "maze4.json"
    if mz.exists():
        data["maze"] = json.loads(mz.read_text())
        # the record's last sentence is a follow-up that did not work yet (rank-1 unembedding edits); the page shows the result only
        data["maze"]["text"] = re.sub(r"\s*Wiring the probe.*?do not fold in yet\.", "", data["maze"]["text"], flags=re.S)
    data["teach"] = teach()
    out = ROOT / "site/games-data.js"
    out.write_text("// generated by scripts/gen_games_data.py from docs/bench/cases/games_qwen3_8b; do not edit\nwindow.GAMES = "
                   + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

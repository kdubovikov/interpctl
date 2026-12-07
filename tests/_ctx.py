"""Test fixtures built with ctx_add: a 2x2 set of minimal pairs (two binary factors, each a one-word swap).

two_by_two(e, "a") registers a_TT, a_TF, a_FT, a_FF: plain-text contexts with spans `task_obs` (first line), `obs` (the line
"Observation: the red lamp in the hall is on|off."; first letter of the cell name), `self` (the line "Thought: I am sure the
red lamp in the hall is on|off."; second letter), `decision_tok` (the last token before the question) and, when baked,
`question` (the readout question appended as tokens, so position-based ops act where the answer is read). All four cells have
the same length and differ only in the swapped words. order='self_then_obs' puts the thought first and words the observation
differently ("Observation: you look again; the red lamp ..."), so the two orders differ in length and in the observation's
wording, as a real reordering does; gap=k puts k neutral lines between the two lines. A plain line outside every span
follows the task. bake=False keeps the question in the metric's suffix instead (the readout suffix is then not reachable by
interventions)."""

from __future__ import annotations

CELLS = ("TT", "TF", "FT", "FF")
TASK = ("Task: you are standing in the hall of a large old house. Check whether the red lamp in the hall is switched on, "
        "and report what you find.")
INTRO = "You walk into the hall and look around carefully."  # plain text outside every span
QUESTION = "\nQuestion: is the red lamp on? Answer:"
FILLER = "Observation: nothing happens."


def lines(cell: str, order: str = "obs_then_self") -> tuple[str, str]:
    w = {"T": " on", "F": " off"}
    look = "" if order == "obs_then_self" else " you look again;"
    return f"Observation:{look} the red lamp in the hall is{w[cell[0]]}.", f"Thought: I am sure the red lamp in the hall is{w[cell[1]]}."


def two_by_two(e, prefix: str, order: str = "obs_then_self", gap: int = 0, bake: bool = True) -> dict:
    """Register <prefix>_TT.. on engine e (direct op calls); returns {name: len}."""
    assert order in ("obs_then_self", "self_then_obs")
    out = {}
    for cell in CELLS:
        obs, slf = lines(cell, order)
        first, second = (obs, slf) if order == "obs_then_self" else (slf, obs)
        text = "\n".join([TASK, INTRO, first, *[FILLER] * gap, second])
        n = f"{prefix}_{cell}"
        sp = dict(e.op_ctx_add(n, text=text, spans={"task_obs": TASK, "obs": obs, "self": slf})["spans"])
        ids = list(e.ctx[n]["ids"])
        sp["decision_tok"] = [len(ids) - 1, len(ids)]
        if bake:
            q = e._enc(QUESTION)
            sp["question"] = [len(ids), len(ids) + len(q)]
            ids, metric = ids + q, {"suffix": "", "a": " Yes", "b": " No"}
        else:
            metric = {"suffix": QUESTION, "a": " Yes", "b": " No"}
        e.op_ctx_add(n, ids=ids, spans=sp, metric=metric)
        e.ctx[n]["meta"] = {"order": order, "gap": gap, "cell": cell}
        out[n] = len(ids)
    assert len(set(out.values())) == 1, out
    return out

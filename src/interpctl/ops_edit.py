"""Edit sessions with an edit-and-verify gate: exact diffs, held-out + specificity + capability checks, keep/rollback.

An edit session holds a list of weight edits, each stored as an exact diff against the weights at the time it was applied
(dense delta block, or rank-1 factors alpha*u v^T) plus the bit-exact base copies of every touched parameter. Rollback
copies the base copies back; export/import move the diffs (not the weights) between servers."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

FORMAT = "interpctl-edit/1"
FORMATS_READ = (FORMAT, "beliefsrc-lab-edit/1")  # exports written before the package was split out are still read
EXPORT_FILES = ("manifest.json", "diffs.safetensors")
INLINE_AUTO = 2 << 20  # edit_export returns the files inline (base64) by default up to this many bytes
INLINE_MAX = 256 << 20  # ... and inline=true refuses beyond this
ATTN, MLP = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")

# ---------------------------------------------------------------------------------------------- bundled eval material
NEUTRAL = [  # plain prose (no chat template)
    "The river begins high in the mountains and winds slowly through three valleys before reaching the sea.",
    "In 1905 the town built a small stone library, which still lends books to anyone with a card.",
    "To make the dough, mix flour and water, let it rest for an hour, and then fold in a little salt.",
    "A prime number is a natural number greater than one that has no divisors other than one and itself.",
    "The committee met on Tuesday to discuss the budget, and the vote was postponed until next month.",
    "Photosynthesis lets green plants turn sunlight, water and carbon dioxide into sugar and oxygen.",
    "Her grandmother kept a garden full of tomatoes, beans and sunflowers behind the old wooden house.",
    "The train from the capital leaves at nine and arrives at the coast just before lunch.",
]
CHAT = [  # unrelated user requests, rendered with the chat template (generation prompt appended)
    "Give me three tips for learning a new language.",
    "What is the difference between a virus and a bacterium?",
    "Write a two-line poem about autumn.",
    "Explain what a hash table is in one paragraph.",
    "How do I convert 5 kilometres to miles?",
    "Suggest a name for a small coffee shop.",
    "Summarise the plot of Cinderella in two sentences.",
    "What should I pack for a weekend hiking trip?",
]
AGENT = [  # text-game agent prompts (ALFWorld-style action phase; hand-written, side-check material only)
    "You are in a kitchen. You see a fridge 1, a countertop 1, a sink 1 and a microwave 1. Your task is to: heat an egg. "
    "You are holding an egg 1. Respond with a Thought and an Action.",
    "Your task is to: put a clean plate in the cabinet. You are at the sinkbasin 1 holding a plate 1 that is dirty. "
    "Respond with a Thought and an Action.",
    "Observation: You arrive at desk 1. On the desk 1, you see a mug 2, a pen 1 and a desklamp 1. Your task is to: "
    "examine the mug with the desklamp. Respond with a Thought and an Action.",
    "Observation: You pick up the apple 1 from the countertop 1. Your task is to: put a cool apple in the countertop. "
    "Respond with a Thought and an Action.",
]


def _mc(cat, prompt, opts):
    return (cat, prompt, opts)  # the correct option is always first; position is irrelevant to the log-prob scoring


CAPABILITY = (
    [_mc("arith", f"Q: What is {q}?\nA:", [f" {a}", *[f" {w}" for w in ws]]) for q, a, ws in [
        ("17 + 25", 42, (32, 52, 41)), ("9 times 8", 72, (64, 81, 63)), ("100 - 37", 63, (73, 67, 53)),
        ("144 divided by 12", 12, (14, 11, 16)), ("15 + 48", 63, (53, 64, 73)), ("7 times 6", 42, (36, 48, 49)),
        ("81 - 27", 54, (64, 44, 56)), ("25 times 4", 100, (90, 110, 125)), ("56 divided by 7", 8, (9, 7, 6)),
        ("123 + 456", 579, (569, 589, 678)), ("13 times 3", 39, (36, 42, 33)), ("1000 - 1", 999, (990, 1001, 899))]]
    + [_mc("fact", f"Q: {q}\nA:", [f" {a}", *[f" {w}" for w in ws]]) for q, a, ws in [
        ("What is the capital of France?", "Paris", ("Lyon", "Berlin", "Madrid")),
        ("What is the chemical formula of water?", "H2O", ("CO2", "NaCl", "O2")),
        ("Which planet is closest to the Sun?", "Mercury", ("Venus", "Mars", "Earth")),
        ("What is the largest ocean on Earth?", "The Pacific", ("The Atlantic", "The Indian", "The Arctic")),
        ("Who wrote Romeo and Juliet?", "Shakespeare", ("Dickens", "Austen", "Tolstoy")),
        ("How many days are in a week?", "seven", ("five", "ten", "twelve")),
        ("At what temperature in Celsius does water boil at sea level?", "100", ("90", "50", "212")),
        ("What is the capital of Japan?", "Tokyo", ("Kyoto", "Osaka", "Seoul")),
        ("Which gas do plants absorb from the air?", "carbon dioxide", ("oxygen", "nitrogen", "helium")),
        ("In which state of matter is ice?", "solid", ("liquid", "gas", "plasma")),
        ("What is the fastest land animal?", "cheetah", ("elephant", "horse", "tortoise")),
        ("How many continents are there?", "seven", ("five", "nine", "three"))]]
    + [_mc("common", f"{p}", [f" {a}", *[f" {w}" for w in ws]]) for p, a, ws in [
        ("The opposite of hot is", "cold", ("warm", "red", "big")),
        ("Which tool is used to cut paper?\nAnswer:", "scissors", ("a spoon", "a pillow", "a bucket")),
        ("A baby dog is called a", "puppy", ("kitten", "calf", "cub")),
        ("The sun rises in the", "east", ("west", "north", "ground")),
        ("Which of these can fly?\nAnswer:", "an eagle", ("a rock", "a table", "a shoe")),
        ("If it is raining you should take", "an umbrella", ("a hammer", "a sandwich", "a lamp")),
        ("A bowling ball is heavier than a feather, so the heavier one is", "the bowling ball", ("the feather", "the same", "neither")),
        ("Monday comes right after", "Sunday", ("Tuesday", "Friday", "Saturday"))]]
    + [_mc("alf", f"{p}\nAction:", [f" {a}", *[f" {w}" for w in ws]]) for p, a, ws in [
        ("Your task is to: heat an egg. You are at the microwave 1 holding an egg 1.", "heat egg 1 with microwave 1",
         ("cool egg 1 with fridge 1", "clean egg 1 with sinkbasin 1", "use egg 1 with desklamp 1")),
        ("You see a mug 1 on the countertop 1. Your task is to: take the mug. You are at the countertop 1.",
         "take mug 1 from countertop 1", ("put mug 1 in sink 1", "examine drawer 1 now", "heat mug 1 with oven 1")),
        ("Your task is to: look at the book under the desklamp. You are at the desk 1 holding the book 1. You see a desklamp 1.",
         "use desklamp 1", ("use drawer 1", "take desklamp 1", "clean desklamp 1")),
        ("Your task is to: put a clean plate in the cabinet. You are at the sinkbasin 1 holding a plate 1 that is dirty.",
         "clean plate 1 with sinkbasin 1", ("heat plate 1 with microwave 1", "cool plate 1 with fridge 1", "use plate 1 with desklamp 1")),
        ("Your task is to: put the apple in the fridge. You are at the fridge 1. The fridge 1 is closed. You are holding apple 1.",
         "open fridge 1", ("close fridge 1", "cool apple 1 with desk 1", "take apple 2 from fridge 1")),
        ("Your task is to: pick up the pillow. The pillow 1 is on the bed 1. You are at the shelf 1.",
         "go to bed 1", ("go to desk 1", "open shelf 1", "take shelf 1")),
        ("Your task is to: cool the tomato. You are holding tomato 1 and standing at the fridge 1, which is open.",
         "cool tomato 1 with fridge 1", ("heat tomato 1 with fridge 1", "clean tomato 1 with fridge 1", "examine tomato 1 with fridge 1")),
        ("Your task is to: put a hot potato on the countertop. You are at the microwave 1 holding potato 1 that is hot. "
         "The countertop 1 is next to you.", "move potato 1 to countertop 1",
         ("heat potato 1 with microwave 1", "cool potato 1 with fridge 1", "go to microwave 1"))]]
)
GEN_PROMPTS = [("chat", "Name the three primary colors."), ("arith", "What is 12 + 30? Answer with just the number."), ("agent", AGENT[0])]


# ---------------------------------------------------------------------------------------------- helpers
def _sha(t: torch.Tensor) -> str:
    a = t.detach().cpu().contiguous().flatten()
    return hashlib.sha256(f"{a.dtype}{tuple(t.shape)}".encode() + a.view(torch.uint8).numpy().tobytes()).hexdigest()


def _spec(x, n: int, what: str):
    """Normalise a rows/cols selector: None (all) | {"start","end"} | sorted-unique index list. Accepts an int, "a:b", a list of ints."""
    from .engine import LabError

    if x is None:
        return None
    if isinstance(x, int):
        x = [x]
    if isinstance(x, str):
        a, _, b = x.partition(":")
        x = {"start": int(a or 0), "end": int(b) if b else n}
    if isinstance(x, dict):
        a, b = int(x.get("start", 0)), int(x.get("end", n))
        if not 0 <= a <= b <= n:
            raise LabError(f"{what} range {a}:{b} outside 0..{n}")
        return {"start": a, "end": b}
    idx = [int(i) % n if -n <= int(i) < n else None for i in x]
    if None in idx or len(set(idx)) != len(idx) or not idx:
        raise LabError(f"{what} must be unique indices in -{n}..{n - 1}")
    return sorted(idx)


def _count(sp, n: int) -> int:
    return n if sp is None else (sp["end"] - sp["start"] if isinstance(sp, dict) else len(sp))


def _ix(rows, cols, device):
    """Index tuple for W[...] selecting the region (works for both reading and in-place assignment)."""
    def one(sp):
        return slice(None) if sp is None else slice(sp["start"], sp["end"]) if isinstance(sp, dict) else torch.tensor(sp, device=device)
    r, c = one(rows), one(cols)
    return (r[:, None], c[None, :]) if isinstance(r, torch.Tensor) and isinstance(c, torch.Tensor) else (r, c)


def _delta(d: dict) -> torch.Tensor:
    """fp32 delta block of a stored diff (dense, or alpha * outer(u, v))."""
    return d["delta"] if "delta" in d else d["alpha"] * (d["u"][:, None] * d["v"][None, :])


def _apply_diff(W: torch.Tensor, d: dict):
    """The single code path that changes weights (edit_apply, replay after a partial rollback, edit_import):
    region = (region.float() + delta).to(W.dtype). 1-D parameters (norm gains, biases; edit_from_model only) take whole-vector diffs."""
    ix = _ix(d["rows"], d["cols"], W.device) if W.dim() == 2 else slice(None)
    W[ix] = (W[ix].float() + _delta(d).to(W.device)).to(W.dtype)


def _jsonable(x):
    if isinstance(x, torch.Tensor):
        return x.tolist() if x.numel() <= 16 else f"<tensor {tuple(x.shape)}>"
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x] if len(x) <= 16 else f"<list of {len(x)}>"
    return x


class EditOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    # ------------------------------------------------------------------ session plumbing
    @property
    def _edit(self):
        return self.__dict__.get("_edit_session")

    def _edit_dir(self, path, write: bool = False) -> Path:
        """Server-side directory of an edit export. A relative name lives under <workdir>/edits/ (no '..'); an absolute path is
        used as given and must be on the SERVER's file system (a laptop path from a remote client is not). A path that cannot
        be created is a LabError that says so."""
        from .engine import LabError

        p = Path(str(path)).expanduser()
        if not p.is_absolute():
            if ".." in p.parts:
                raise LabError(f"path {str(path)!r}: a relative edit path is a name under the server's <workdir>/edits/; '..' is not allowed")
            p = self.workdir / "edits" / p
        if write:
            try:
                p.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise LabError(f"cannot create {p} on the server ({type(e).__name__}: {e}). Paths are resolved on the server, not on your "
                               f"machine: pass a relative name such as 'my_edit' (it goes to <workdir>/edits/my_edit) or a server-side "
                               f"absolute path, and fetch the files with edit_export inline=true / the CLI's save_to=<local dir>") from None
        return p

    def _edit_sess(self, name: str) -> dict:
        from .engine import LabError

        s = self._edit
        if s is None:
            raise LabError("no edit session is active; start one with edit_begin(name) (or edit_import)")
        if s["name"] != name:
            raise LabError(f"the active edit session is {s['name']!r}, not {name!r} (one session at a time)")
        return s

    def _edit_guard(self):
        from .engine import LabError

        if self.orig_weights:
            raise LabError(f"legacy weights_edit edits are active on {sorted(self.orig_weights)}; run weights_reset first "
                           f"(edit sessions need to know the base weights exactly)")

    def _params(self) -> dict:
        return dict(self.hf.named_parameters())

    def _resolve_param(self, param: str, layer=None) -> str:
        from .engine import LabError

        P = self._params()
        if param in P:
            return param
        if layer is not None:
            for sub in ("self_attn", "mlp"):
                n = f"model.layers.{int(layer)}.{sub}.{param}.weight"
                if n in P:
                    return n
        raise LabError(f"unknown param {param!r}" + ("" if layer is not None else " (short names like 'o_proj' need layer=)")
                       + "; e.g. model.layers.17.self_attn.o_proj.weight. Tied weights (lm_head) are the embed_tokens parameter")

    def _touch(self, s: dict, param: str):
        """First touch of a parameter in this session: keep a bit-exact CPU copy of its base value."""
        if param not in s["base"]:
            W = self._params()[param]
            s["base"][param] = W.detach().clone().cpu()
            s["base_sha"][param] = _sha(W)

    def _restore(self, s: dict):
        P = self._params()
        with torch.no_grad():
            for k, v in s["base"].items():
                P[k].copy_(v.to(P[k].device))
        self.cache.clear()

    @contextlib.contextmanager
    def _at_base(self, s: dict):
        """Temporarily run with the base weights (the session's edits are put back on exit, bit-exactly)."""
        P = self._params()
        cur = {k: P[k].detach().clone() for k in s["base"]}
        self._restore(s)
        try:
            yield
        finally:
            with torch.no_grad():
                for k, v in cur.items():
                    P[k].copy_(v)
            self.cache.clear()

    def _edit_summary(self, e: dict) -> dict:
        return {k: e[k] for k in ("id", "kind", "param", "shape", "rows", "cols", "fro", "rel", "n_changed", "args", "note") if k in e}

    def _result_sha(self, s: dict) -> dict:
        P = self._params()
        return {k: _sha(P[k]) for k in s["base"]}

    def op_edit_begin(self, name: str, note: str = ""):
        """Open an edit session called `name` (one at a time). Edits made with edit_apply are stored as exact diffs against
        the weights they were applied to, the touched parameters' base values are kept (CPU) so edit_rollback restores them
        bit-exactly, and every activation cache is dropped whenever weights change. Refused while legacy weights_edit edits
        are active (weights_reset first). The session ends with edit_rollback (weights back to base) -- export first
        (edit_export) if you want to keep the diffs, or edit_rollback keep_open=true to reset the weights and keep the (now empty)
        session for the next trial; edit_keep only records a decision and leaves the weights edited."""
        from .engine import LabError

        if self._edit is not None:
            raise LabError(f"edit session {self._edit['name']!r} is still active; edit_rollback it first (edit_export to keep its diffs)")
        self._edit_guard()
        self.__dict__["_edit_session"] = {"name": name, "note": note, "edits": [], "base": {}, "base_sha": {}, "kept": False,
                                          "last_eval": None, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        return {"session": name, "n_edits": 0, "note": note}

    def op_edit_status(self, name: str | None = None, limit: int = 50):
        """The active session: its edits (kind, param, region, Frobenius norm of the delta and relative to the region's
        weights, number of changed entries), touched parameters, whether the weights currently differ from base (bitwise
        comparison with the saved base copies), and the last edit_eval verdict. The three lists are cut to their first
        `limit` entries (n_edits / n_touched / n_differ give the full counts; limit=0 for no cut). Without a session:
        {"session": null}."""
        s = self._edit
        if s is None or (name and s["name"] != name):
            return {"session": None, "active": s["name"] if s else None}
        P = self._params()

        def same(k):
            a, b = P[k].detach().contiguous(), s["base"][k].to(P[k].device).contiguous()
            return torch.equal(a.view(torch.uint8), b.view(torch.uint8))

        def cut(x):
            return x[:limit] if limit else x
        edits, touched = s["edits"], sorted(s["base"])
        differ = [k for k in touched if not same(k)]
        return {"session": s["name"], "kept": s["kept"], "note": s["note"], "created": s["created"],
                "n_edits": len(edits), "edits": [self._edit_summary(e) for e in cut(edits)],
                "n_touched": len(touched), "touched": cut(touched), "n_differ": len(differ), "weights_differ_from_base": cut(differ),
                "last_eval": s["last_eval"], "legacy_weight_edits": sorted(self.orig_weights)}

    def op_edit_check_inert(self, name: str | None = None, ctxs: list | None = None, tol: float = 1e-4):
        """Does the session's edit change the forward pass at all? Runs `ctxs` (default: up to 8 registered contexts) at the
        base and at the edited weights and reports the largest |change| of the next-token log-probs (every position, the full
        vocabulary) and of each layer's residual output (relative to its norm). inert = max |d logp| <= tol. An edit with
        ||delta|| > 0 that is inert was cancelled downstream, e.g. scaling a whole o_proj under Gemma-2's post-attention
        RMSNorm or a head's q_proj rows under Qwen3's q_norm (`cancelled`: such an edit cannot be the cause of anything).
        Bisect a multi-edit session with edit_rollback to_edit=k."""
        from .engine import LabError

        s = self._edit if name is None else self._edit_sess(name)
        if s is None:
            raise LabError("no edit session is active; start one with edit_begin(name) (or edit_import / edit_from_model)")
        names = list(ctxs or list(self.ctx)[:8])
        if not names:
            raise LabError("no contexts: pass ctxs=[...] (ctx_add first)")
        Ls = list(range(self.L))

        def fwd():
            out = []
            for n in names:
                ids = self._get_ctx(n)["ids"]
                lp, got = self._forward([ids], [[]], capture={"resid": Ls}, lp_pos=[list(range(len(ids)))])
                out.append((lp[0], [got["resid"][l][0] for l in Ls]))
            return out
        ed = fwd()
        with self._at_base(s):
            base = fwd()
        dlp = max(float((a[0] - b[0]).abs().max()) for a, b in zip(ed, base))
        rel = [max(float((a[1][l] - b[1][l]).norm() / b[1][l].norm().clamp_min(1e-30)) for a, b in zip(ed, base)) for l in Ls]
        fro = float(np.sqrt(sum(float(_delta(e).norm()) ** 2 for e in s["edits"])))
        inert = dlp <= float(tol)
        return {"session": s["name"], "n_edits": len(s["edits"]), "ctxs": names, "delta_fro": fro, "max_abs_dlogp": dlp,
                "max_resid_rel_per_layer": rel, "inert": inert, "cancelled": inert and fro > 0, "tol": tol}

    # ------------------------------------------------------------------ applying edits
    def _region(self, param, W, head, rows, cols):
        from .engine import LabError

        R, C = W.shape
        rows, cols = _spec(rows, R, "rows"), _spec(cols, C, "cols")
        if head is not None:
            head, tail = int(head), param.rsplit(".", 2)[-2]
            n_heads = self.hf.config.num_key_value_heads if tail in ("k_proj", "v_proj") else self.H
            if tail not in ATTN or not 0 <= head < n_heads:
                raise LabError(f"head= needs an attention projection (q/k/v/o_proj) and a head index < {n_heads} "
                               f"(k/v_proj use KV heads); got {tail!r}, head={head}")
            span = {"start": head * self.hd, "end": (head + 1) * self.hd}
            if tail == "o_proj":
                if cols is not None:
                    raise LabError("head= already selects the o_proj columns; do not pass cols")
                cols = span
            else:
                if rows is not None:
                    raise LabError("head= already selects the rows; do not pass rows")
                rows = span
        return rows, cols

    def _vec(self, spec, n, what):
        from .engine import LabError

        v = self._dir(spec).to(torch.float32)
        if v.dim() != 1 or v.shape[0] != n:
            nm = f"direction {spec!r}" if isinstance(spec, str) else "the vector"
            raise LabError(f"{what}: {nm} has length {tuple(v.shape)} but needs {n} "
                           f"(rows = the parameter's outputs, cols = its inputs; side='out' directions live in the region's row "
                           f"space, side='in' in its column space; dir_save registers vectors of any length)")
        return v

    def op_edit_head_dir(self, name: str, layer: int, head: int, pos_ctxs: list, neg_ctxs: list, pos="decision", space: str = "resid"):
        """Register the direction that one attention head's output differs by between two context groups: mean over pos_ctxs
        minus mean over neg_ctxs of the head's output at `pos` (default the decision token, which is the last question token
        for baked contexts). space='resid': the head's write into the residual stream, W_O[:, head slice] @ z (length d; use
        with edit_apply project_out side='out' on o_proj head=h -- removes that write direction from what the head can say);
        space='z': the head's pre-o_proj output z (length head_dim; use with side='in'). Cost: one forward per uncached
        context. Uses the CURRENT weights: space='resid' multiplies by the current W_O, which is the edited one if a session already
        touched that slice. The registry entry records the contexts, so it is reproducible; returns the norm and, for space='resid', the
        top tokens it promotes/suppresses through the unembedding.
        neg_ctxs=[] registers the plain mean over pos_ctxs instead of a difference: the head's typical output on those contexts.
        In z-space it is the anchor that lets a rank-1 read of a difference direction d be centred: z . d has a constant offset
        m . d, and a second rank-1 edit along m (z . m is nearly constant on similar contexts) cancels it."""
        from .engine import LabError

        if space not in ("resid", "z") or not 0 <= int(head) < self._nh(layer):
            raise LabError("space must be 'resid' or 'z' and head < n_heads")
        if space == "resid" and self._sandwich_norms():
            raise LabError("space='resid' takes W_O z as the head's write into the residual stream; this model normalises the "
                           "attention output first (Gemma-2 post-attention norm), so it is not. Use space='z' (pre-o_proj output)")
        def mean(ns):
            return torch.stack([self._cached(n, "head", layer)[self._pos(self._get_ctx(n), pos), int(head)].mean(0) for n in ns]).mean(0)
        if not pos_ctxs:
            raise LabError("pos_ctxs must name at least one context")
        z = mean(pos_ctxs) - mean(neg_ctxs) if neg_ctxs else mean(pos_ctxs)
        vec = z
        if space == "resid":
            hd = self._hd(layer)  # o_proj input = [heads, head size] on every family (arch.describe)
            Wo = self._oproj(layer).weight[:, int(head) * hd:(int(head) + 1) * hd].float().cpu()
            vec = Wo @ z
        self.dirs[name] = {"vec": vec, "layer": layer, "site": f"head{head}:{space}", "norm": float(vec.norm()), "how": "head_diffmeans",
                           "pos_ctxs": pos_ctxs, "neg_ctxs": neg_ctxs}
        out = {"name": name, "space": space, "norm": float(vec.norm()), "z_norm": float(z.norm())}
        if space == "resid":
            out["vocab"] = self._vocab(vec)
        return out

    def op_edit_apply(self, name: str, kind: str, param: str, layer: int | None = None, head: int | None = None,
                      rows=None, cols=None, dir=None, side: str = "out", factor: float | None = None, alpha: float = 1.0,
                      u=None, v=None, norm: float | None = None, seed: int = 0, src_param: str | None = None,
                      src_layer: int | None = None, src_head: int | None = None, src_rows=None, src_cols=None,
                      blend: float = 1.0, note: str = ""):
        """Apply one edit inside the active session; it acts on the current weights (so edits compose) and is stored as an
        exact diff. Returns its summary: shape of the edited region, ||delta||_F, ||delta||_F relative to the region's own
        norm, number of changed entries.
        param: full name (model.layers.17.self_attn.o_proj.weight) or a short name (o_proj, q_proj, k_proj, v_proj, gate_proj,
        up_proj, down_proj) with layer=. Weights are [out, in]: rows = outputs, cols = inputs. Region: rows= / cols= select a
        sub-block (int, [indices], "a:b" or {"start","end"}); head=h on o_proj selects its input columns h*hd:(h+1)*hd (that
        head's output), on q_proj the head's rows, on k_proj/v_proj the KV head's rows (GQA: KV head, not query head).
        kinds:
         project_out  remove a unit direction from the region: side='out' W <- (I - v v^T) W (v in the region's row space,
                      e.g. a residual-stream direction for an o_proj), side='in' W <- W (I - v v^T) (v in the column space,
                      e.g. a head's z-space for o_proj with head=). dir = registry name or a list (edit_head_dir
                      makes per-head directions). Rank-1 diff. In bf16 the removed component
                      is only zero up to rounding.
         scale        region *= factor (factor=0 zeroes it: a head's o_proj columns with factor 0 = ablating the head for
                      every input, exactly like ablate/zero). Dense diff.
         rank1        region += alpha * u v^T (u over rows, v over cols; lists or registry names; "random" = seeded unit
                      random vector). norm= rescales alpha so that ||delta||_F = norm (sign of alpha kept): the same-norm
                      random control for another edit.
         set_from     region <- region + blend * (src - region), src = the current values of src_param[src_rows, src_cols]
                      (src_layer / src_head work like layer / head); shapes must match. Dense diff.
        Cost: negligible (one weight block); caches are dropped, so the next activation op recomputes."""
        from .engine import LabError

        s = self._edit_sess(name)
        self._edit_guard()
        P = self._params()
        pname = self._resolve_param(param, layer)
        W = P[pname]
        rows, cols = self._region(pname, W, head, rows, cols)
        nr, nc = _count(rows, W.shape[0]), _count(cols, W.shape[1])
        ix = _ix(rows, cols, W.device)
        B = W[ix].float().clone()  # clone: for fp32 .float() is a view of W, which the edit then changes
        args = _jsonable({"param": pname, "head": head, "dir": dir, "side": side, "factor": factor, "alpha": alpha, "u": u, "v": v,
                          "norm": norm, "seed": seed, "src_param": src_param, "src_layer": src_layer, "src_head": src_head,
                          "src_rows": src_rows, "src_cols": src_cols, "blend": blend})
        d = {"rows": rows, "cols": cols}
        if kind == "project_out":
            if dir is None or side not in ("out", "in"):
                raise LabError("project_out needs dir= and side='out'|'in'")
            x = self._vec(dir, nr if side == "out" else nc,
                          f"project_out dir on {pname} (side={side!r}: the {'row' if side == 'out' else 'column'} space, "
                          f"{nr if side == 'out' else nc} entries)").to(W.device)
            x = x / x.norm()
            d.update(alpha=-1.0, u=x if side == "out" else B @ x, v=B.T @ x if side == "out" else x)
        elif kind == "scale":
            if factor is None:
                raise LabError("scale needs factor=")
            d["delta"] = (float(factor) - 1.0) * B
        elif kind == "rank1":
            def rv(spec, n, tag, sd):
                if isinstance(spec, str) and spec == "random":
                    g = torch.Generator().manual_seed(int(seed) * 2 + sd)
                    x = torch.randn(n, generator=g)
                    return x / x.norm()
                if spec is None:
                    raise LabError("rank1 needs u= and v=")
                return self._vec(spec, n, tag)
            uu = rv(u, nr, f"rank1 u on {pname} (its {nr} output rows)", 0).to(W.device)
            vv = rv(v, nc, f"rank1 v on {pname} (its {nc} input columns)", 1).to(W.device)
            a = float(alpha)
            if norm is not None:
                a = float(np.sign(a) or 1.0) * float(norm) / float(uu.norm() * vv.norm())
            d.update(alpha=a, u=uu, v=vv)
        elif kind == "set_from":
            if src_param is None:
                raise LabError("set_from needs src_param=")
            sname = self._resolve_param(src_param, src_layer if src_layer is not None else layer)
            S = P[sname]
            srows, scols = self._region(sname, S, src_head, src_rows, src_cols)
            if (_count(srows, S.shape[0]), _count(scols, S.shape[1])) != (nr, nc):
                raise LabError(f"source region is {_count(srows, S.shape[0])}x{_count(scols, S.shape[1])}, destination {nr}x{nc}")
            d["delta"] = float(blend) * (S[_ix(srows, scols, S.device)].float().to(W.device) - B)
            args["src_param"] = sname
        else:
            raise LabError("kind must be project_out | scale | rank1 | set_from")
        # touch, apply through the shared path, and store the diff on CPU (dense diffs store the realised change new - old)
        self._touch(s, pname)
        d = {k: (x.detach().cpu().float() if isinstance(x, torch.Tensor) else x) for k, x in d.items()}
        _apply_diff(W, d)
        if "delta" in d:
            d["delta"] = (W[ix].float().cpu() - B.cpu())
        self.cache.clear()
        dl = _delta(d)
        fro = float(dl.norm())
        e = {"id": len(s["edits"]), "kind": kind, "param": pname, "shape": [nr, nc], "rows": rows, "cols": cols,
             "fro": fro, "rel": fro / max(float(B.norm()), 1e-30), "n_changed": int((dl != 0).sum()), "args": args,
             "note": note, **{k: d[k] for k in ("delta", "alpha", "u", "v") if k in d}}
        s["edits"].append(e)
        s["kept"] = False
        return {"session": name, "n_edits": len(s["edits"]), **self._edit_summary(e)}

    # ------------------------------------------------------------------ rollback / keep
    def op_edit_rollback(self, name: str, to_edit: int = 0, keep_open: bool = False):
        """Restore the base weights bit-exactly (the touched parameters are copied back from the session's saved base values,
        and checked against the recorded sha256). to_edit=0 (default) ends the session, unless keep_open=true: the weights are
        restored and the session stays open with no edits (and no eval verdict), ready for the next edit_apply / edit_lstsq trial under
        the same name (a closed session needs edit_begin again). to_edit=k keeps the first k edits: base is restored and edits
        0..k-1 are replayed from their diffs; the session stays open (keep_open has no effect). Drops all caches. Returns {"session",
        "dropped_edits", "remaining_edits", "closed", "bit_exact_base" (checked whenever the base is fully restored, i.e. to_edit=0)}."""
        from .engine import LabError

        s = self._edit_sess(name)
        k = int(to_edit)
        if not 0 <= k <= len(s["edits"]):
            raise LabError(f"to_edit must be in 0..{len(s['edits'])}")
        self._restore(s)
        P = self._params()
        exact = all(_sha(P[p]) == h for p, h in s["base_sha"].items())
        dropped = len(s["edits"]) - k
        if k == 0 and not keep_open:
            self.__dict__["_edit_session"] = None
        else:
            for e in s["edits"][:k]:
                _apply_diff(P[e["param"]], e)
            del s["edits"][k:]
            s["kept"], s["last_eval"] = False, None
        self.cache.clear()
        return {"session": name, "dropped_edits": dropped, "remaining_edits": k, "closed": k == 0 and not keep_open,
                "bit_exact_base": exact if k == 0 else None}

    def op_edit_keep(self, name: str, force: bool = False, note: str = ""):
        """Record the decision to keep the session's edits (weights stay edited; the session stays open so you can still
        export or roll back). Refused unless the last edit_eval covers all current edits and its verdict was 'keep' (or
        'report_only' when no thresholds were declared); force=True overrides."""
        from .engine import LabError

        s = self._edit_sess(name)
        ev = s["last_eval"]
        if not force:
            if ev is None or ev["n_edits"] != len(s["edits"]):
                raise LabError("no edit_eval covers the current edits; run edit_eval (or force=true)")
            if ev["verdict"] == "reject":
                raise LabError(f"the last edit_eval verdict is reject: {ev['reasons']}; roll back or force=true")
        s["kept"] = True
        return {"session": name, "kept": True, "n_edits": len(s["edits"]), "last_eval": ev, "note": note}

    # ------------------------------------------------------------------ export / import
    def op_edit_export(self, name: str, path: str, overwrite: bool = False, inline: bool | None = None):
        """Write the session to directory `path` ON THE SERVER: manifest.json (format, model name, dtype, per-parameter shape +
        sha256 of the base weights and of the edited weights, every edit's args / region / norms / diff representation and tensor
        sha256, the last eval verdict) and diffs.safetensors (dense deltas or rank-1 factors, fp32). edit_import on a server
        with the same base weights reapplies it exactly. Does not end the session.
        Paths: a relative `path` is a name under the server's <workdir>/edits/ (e.g. path=fact1 -> <workdir>/edits/fact1; no
        '..'); an absolute path is used as given and must be creatable on the server, otherwise a LabError (a laptop path such as
        /Users/me/x does not exist on a remote server: use a relative name, and fetch the files with `inline`). edit_import /
        edit_ivs / edit_export_lora src= take the same names.
        inline: whether the result carries the files so a remote client can save them. null (default) = inline when the two
        files total <= 2 MiB, true = always (refused above 256 MiB: copy those from the server), false = never. Result:
        {"path": absolute server path, "files": ["manifest.json", "diffs.safetensors"], "bytes", "n_edits", "params",
        "inlined": bool, "files_b64": {file name: base64 of its bytes} (when inlined)}. The CLI writes the inline files
        for you: `interpctl edit_export name=e path=fact1 save_to=./fact1` (client-side key; it implies inline=true) puts
        them in ./fact1 and prints "saved_to" instead of the bytes; edit_import accepts the same files back (`files_b64`, or the
        CLI's `load_from=./fact1`)."""
        from safetensors.torch import save_file

        from .engine import LabError

        s = self._edit_sess(name)
        if inline not in (None, True, False):
            raise LabError("inline must be true, false or null")
        d = self._edit_dir(path)
        if (d / "manifest.json").exists() and not overwrite:
            raise LabError(f"{d}/manifest.json exists; pass overwrite=true")
        d = self._edit_dir(path, write=True)
        P = self._params()
        tensors, edits = {}, []
        for e in s["edits"]:
            ent = {k: e[k] for k in ("id", "kind", "param", "shape", "rows", "cols", "fro", "rel", "n_changed", "args", "note")}
            if "delta" in e:
                ent["rep"], keys = "delta", ("delta",)
            else:
                ent["rep"], ent["alpha"], keys = "rank1", e["alpha"], ("u", "v")
            for k in keys:
                tensors[f"e{e['id']}.{k}"] = e[k].contiguous().clone()
                ent.setdefault("tensor_sha256", {})[k] = _sha(e[k])
            edits.append(ent)
        man = {"format": FORMAT, "session": name, "model": self.model_name, "dtype": self.dtype, "note": s["note"],
               "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "edits": edits,
               "params": {p: {"shape": list(P[p].shape), "base_sha256": s["base_sha"][p], "result_sha256": _sha(P[p])} for p in s["base"]},
               "last_eval": s["last_eval"]}
        try:
            save_file(tensors, str(d / "diffs.safetensors"))
            (d / "manifest.json").write_text(json.dumps(man, indent=1))
        except OSError as e:
            raise LabError(f"cannot write into {d} on the server ({type(e).__name__}: {e})") from None
        size = sum((d / f).stat().st_size for f in EXPORT_FILES)
        res = {"path": str(d.resolve()), "files": list(EXPORT_FILES), "n_edits": len(edits), "params": sorted(s["base"]),
               "bytes": (d / "diffs.safetensors").stat().st_size, "inlined": False}
        if inline is True and size > INLINE_MAX:
            raise LabError(f"the export is {size} bytes, over the {INLINE_MAX} inline limit; it is written on the server at {d.resolve()} (copy it from there)")
        if inline is True or (inline is None and size <= INLINE_AUTO):
            res["files_b64"] = {f: base64.b64encode((d / f).read_bytes()).decode() for f in EXPORT_FILES}
            res["inlined"] = True
        return res

    def op_edit_import(self, path: str | None = None, name: str | None = None, force: bool = False, files_b64: dict | None = None):
        """Read an exported edit directory (`path`: a name under <workdir>/edits/ or a server-side absolute path, as in
        edit_export; or `files_b64` = {"manifest.json": base64, "diffs.safetensors": base64}, the inline payload of edit_export, which is
        written to <workdir>/edits/_inline_import/ first and imported from there; the CLI's `load_from=<local dir>` builds it
        from a local export directory), check it against this server, and apply it as a new active session (name defaults
        to the manifest's). Checks: model name and dtype equal; every parameter exists with the manifest's shape; sha256 of
        the current weights equals the manifest's base checksum (the weights must be the unedited base: no session, no
        legacy edits); the diff tensors match their recorded sha256; afterwards the edited weights' sha256 is compared
        with the manifest's (`reproduced`; fp32 add is device independent so this is expected to be true even across
        CPU/GPU). force=true downgrades model/dtype/base-checksum mismatches to warnings (the edit is then applied to
        different weights)."""
        from safetensors.torch import load_file

        from .engine import LabError

        if self._edit is not None:
            raise LabError(f"edit session {self._edit['name']!r} is active; edit_rollback it first")
        self._edit_guard()
        if files_b64 is not None:
            if set(files_b64) != set(EXPORT_FILES):
                raise LabError(f"files_b64 needs exactly the keys {list(EXPORT_FILES)}")
            d = self._edit_dir("_inline_import", write=True)
            for f in EXPORT_FILES:
                (d / f).write_bytes(base64.b64decode(files_b64[f]))
        elif path is None:
            raise LabError("pass path= (an exported edit directory on the server) or files_b64=")
        else:
            d = self._edit_dir(path)
        if not (d / "manifest.json").exists():
            raise LabError(f"no manifest.json in {d} (paths are resolved on the server: a relative name is under <workdir>/edits/)")
        man = json.loads((d / "manifest.json").read_text())
        if man.get("format") not in FORMATS_READ:
            raise LabError(f"unknown format {man.get('format')!r}")
        P, warn = self._params(), []
        for what, mine in (("model", self.model_name), ("dtype", self.dtype)):
            if man[what] != mine:
                if not force:
                    raise LabError(f"manifest {what} {man[what]!r} != server {mine!r} (force=true to override)")
                warn.append(f"{what} mismatch: {man[what]!r} vs {mine!r}")
        for p, info in man["params"].items():
            if p not in P or list(P[p].shape) != info["shape"]:
                raise LabError(f"parameter {p} missing or of another shape on this server")
            if _sha(P[p]) != info["base_sha256"]:
                if not force:
                    raise LabError(f"base weights of {p} differ from the exported base (checksum mismatch); force=true to apply anyway")
                warn.append(f"base checksum mismatch on {p}")
        T = load_file(str(d / "diffs.safetensors"))
        for ent in man["edits"]:
            for k, h in ent["tensor_sha256"].items():
                if _sha(T[f"e{ent['id']}.{k}"]) != h:
                    raise LabError(f"diff tensor e{ent['id']}.{k} is corrupt (sha256 mismatch)")
        self.op_edit_begin(name or man["session"], note=f"imported from {d}")
        s = self._edit
        try:
            for ent in man["edits"]:
                e = {k: ent[k] for k in ("id", "kind", "param", "shape", "rows", "cols", "fro", "rel", "n_changed", "args", "note")}
                if ent["rep"] == "delta":
                    e["delta"] = T[f"e{ent['id']}.delta"].float()
                else:
                    e.update(alpha=ent["alpha"], u=T[f"e{ent['id']}.u"].float(), v=T[f"e{ent['id']}.v"].float())
                self._touch(s, e["param"])
                _apply_diff(P[e["param"]], e)
                s["edits"].append(e)
        except Exception:
            self._restore(s)
            self.__dict__["_edit_session"] = None
            raise
        self.cache.clear()
        res = self._result_sha(s)
        reproduced = all(res[p] == info["result_sha256"] for p, info in man["params"].items())
        return {"session": s["name"], "n_edits": len(s["edits"]), "params": sorted(s["base"]), "reproduced": reproduced, "warnings": warn,
                "model": man["model"], "exported_last_eval": man.get("last_eval")}

    # ------------------------------------------------------------------ measurement pieces of the gate
    def _chat_ids(self, text: str) -> list[int]:
        s = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        return self._enc(s)

    def _gate_texts(self) -> dict:
        return {"neutral": [self._enc(t) for t in NEUTRAL], "chat": [self._chat_ids(t) for t in CHAT],
                "agent": [self._chat_ids(t) for t in AGENT]}

    def _text_logprobs(self) -> dict:
        out = {}
        for cat, rows in self._gate_texts().items():
            lps = []
            for r in rows:  # one text per forward: identical shapes in base and edited runs
                lp, _ = self._forward([r], [[]], lp_pos=[list(range(len(r)))])
                lps.append(lp[0])
            out[cat] = lps
        return out

    @staticmethod
    def _kl(ref: dict, cur: dict) -> dict:
        """Token-level KL(base || edited) over every position of each text (nats)."""
        out = {}
        for cat in ref:
            per = [((lb.exp() * (lb - le)).sum(-1)).clamp_min(0) for lb, le in zip(ref[cat], cur[cat])]
            allk = torch.cat(per)
            out[cat] = {"mean_kl": float(allk.mean()), "mean_kl_x1e6": round(float(allk.mean()) * 1e6, 3), "max_kl": float(allk.max()), "n_tokens": int(allk.numel()),
                        "per_text": [float(p.mean()) for p in per]}
        return out

    def _capability(self) -> dict:
        """Log-prob of each option given the prompt; returns per-item option scores."""
        scores = []
        for cat, prompt, opts in CAPABILITY:
            base = self._enc(prompt)
            toks = [self._enc(o) for o in opts]
            rows = [base + t for t in toks]
            pos = [list(range(len(base) - 1, len(base) - 1 + len(t))) for t in toks]
            lp, _ = self._forward(rows, [[]] * len(rows), lp_pos=pos)
            scores.append([float(sum(lp[q][i, t] for i, t in enumerate(toks[q]))) for q in range(len(rows))])
        return {"scores": scores}

    @staticmethod
    def _cap_stats(base: dict, cur: dict) -> dict:
        cats = [c[0] for c in CAPABILITY]
        sb, sc = np.array(base["scores"]), np.array(cur["scores"])
        ok_b, ok_c = sb.argmax(1) == 0, sc.argmax(1) == 0  # the correct option is always index 0
        per = {c: {"n": cats.count(c), "base_acc": float(np.mean([ok_b[i] for i, x in enumerate(cats) if x == c])),
                   "edited_acc": float(np.mean([ok_c[i] for i, x in enumerate(cats) if x == c]))} for c in dict.fromkeys(cats)}
        return {"n_items": len(cats), "base_acc": float(ok_b.mean()), "edited_acc": float(ok_c.mean()),
                "acc_drop": float(ok_b.mean() - ok_c.mean()), "n_lost": int((ok_b & ~ok_c).sum()), "n_gained": int((~ok_b & ok_c).sum()),
                "mean_logp_correct": {"base": float(sb[:, 0].mean()), "edited": float(sc[:, 0].mean())},
                "mean_margin": {"base": float((sb[:, 0] - sb[:, 1:].max(1)).mean()), "edited": float((sc[:, 0] - sc[:, 1:].max(1)).mean())},
                "by_category": per, "lost": [i for i in np.nonzero(ok_b & ~ok_c)[0].tolist()]}

    def _gen_samples(self, n: int) -> list:
        out = []
        for tag, text in GEN_PROMPTS:
            ids = self._chat_ids(text)
            out.append({"kind": tag, "prompt": text, "text": self._generate({"ids": ids}, [], int(n))})
        return out

    def _metric_fp(self, m):
        """Metric with every named probe direction replaced by its current vector's sha (so re-registering the name changes it)."""
        if isinstance(m, dict):
            return {k: ({"dir": _sha(self._dir(v).detach().cpu().float())} if k == "probe" else self._metric_fp(v)) for k, v in m.items()}
        return m

    # ------------------------------------------------------------------ side checks of the gate (edit_eval in ops_dataset.py)
    @staticmethod
    def _gate_keys(gen_tokens: int) -> tuple[str, str]:
        """Memo keys (capability, generation) of the base-side measurements (self.__dict__["_gate_base"])."""
        return json.dumps(("cap",), default=str, sort_keys=True), json.dumps(("gen", int(gen_tokens), GEN_PROMPTS), default=str, sort_keys=True)

    def _gate_side_base(self, s: dict, neutral: bool, capability: bool, generate: bool, gen_tokens: int, fresh_base: bool) -> dict:
        """Base-weight side measurements; the caller runs this INSIDE self._at_base(s). Capability and generation are
        memoised (fresh_base recomputes them); the KL reference log-probs are always recomputed. Returns
        {"base_lp", "base_cap", "base_gen", "reused": [labels of memo hits]}."""
        memo, reused = self.__dict__.setdefault("_gate_base", {}), []
        kcap, kgen = self._gate_keys(gen_tokens)
        for lab, k, on in (("capability", kcap, capability), ("generation", kgen, generate)):
            if not on:
                continue
            if fresh_base:
                memo.pop(k, None)
            elif k in memo:
                reused.append(lab)
        base_lp = self._text_logprobs() if neutral else None
        if capability and kcap not in memo:
            memo[kcap] = self._capability()
        if generate and kgen not in memo:
            memo[kgen] = self._gen_samples(gen_tokens)
        return {"base_lp": base_lp, "base_cap": memo.get(kcap), "base_gen": memo.get(kgen), "reused": reused}

    def _gate_side_edited(self, base: dict, neutral: bool, capability: bool, generate: bool, gen_tokens: int) -> dict:
        """With the edited weights active: the specificity / capability / generation pieces of the gate result."""
        res = {}
        if neutral:
            res["specificity"] = self._kl(base["base_lp"], self._text_logprobs())
        if capability:
            res["capability"] = self._cap_stats(base["base_cap"], self._capability())
        if generate:
            ed = self._gen_samples(gen_tokens)
            res["generation"] = [{"kind": b["kind"], "prompt": b["prompt"], "before": b["text"], "after": a["text"], "same": a["text"] == b["text"]}
                                 for b, a in zip(base["base_gen"], ed)]
        return res

    @staticmethod
    def _gate_side_checks(th: dict, res: dict) -> list[dict]:
        """The max_kl and max_capability_drop checks of the verdict."""
        checks = []
        if "max_kl" in th:
            checks += [{"check": f"mean KL [{c}]", "value": v["mean_kl"], "threshold": th["max_kl"], "pass": bool(v["mean_kl"] <= th["max_kl"])}
                       for c, v in res["specificity"].items()]
        if "max_capability_drop" in th:
            dr = res["capability"]["acc_drop"]
            checks.append({"check": "capability accuracy drop", "value": dr, "threshold": th["max_capability_drop"],
                           "pass": bool(dr <= th["max_capability_drop"])})
        return checks

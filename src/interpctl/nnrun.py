"""The forward core on nnsight: one trace of the model's inner module (`engine.base`) reads and writes activations and returns the
module's output (last hidden state, cache).

nnsight serves a module's input and output in the order the model reaches them, so a trace's reads and writes must be issued in
forward order. A `Prog` collects them as events (`on_input(module, fn)`, `on_output(module, fn)`) and `run`s them sorted by the
module's true execution order, measured once per engine by a probe forward (`exec_order`: the order each module is entered and
left). Events on the same input / output run in the order they were added, so interventions added before a capture are seen by it,
like hooks registered in that order were. `fn` gets the module's first input tensor / its output (a tensor, or a tuple whose first
element is the activation), edits it in place and returns None, or returns a replacement.

`plan(engine, ivs_per_row, capture)` builds the Prog of the standard sites (engine.SITES / READER_SITES, `attnw`, `vfirst`):
interventions first, then the captures into `got` = {site: {layer: cpu tensor}} (taken after the interventions at that site). The
kernel interventions (`kernel`, `state`, `conv_tap`) are not sites: the kernel dispatcher (ops_state.py) applies them inside the
layers' kernel calls, around the trace (Engine._forward_scope).

Envoys come from `engine.nn`: nnterp's `StandardizedTransformer` for HF families, `nnsight.NNsight` for fla models (arch.wrap); a
module of the HF model is found in it by its path.
"""

from __future__ import annotations

import functools

import torch

from ._errors import LabError

KERNEL_KINDS = ("kernel", "state", "conv_tap")
STOP = object()  # an event fn returns it to end the trace after that event (the rest of the forward does not run)


# ---------------------------------------------------------------------------------------------------- modules and order
def _paths(eng) -> dict:
    p = eng.__dict__.get("_mod_paths")
    if p is None:
        p = eng.__dict__["_mod_paths"] = {id(m): n for n, m in reversed(list(eng.hf.named_modules()))}
    return p


def envoy(eng, mod):
    """The nnsight envoy of a module of the HF model (cached): its path from the model root, attributes and integer indices."""
    cache = eng.__dict__.setdefault("_envoys", {})
    e = cache.get(id(mod))
    if e is None:
        name = _paths(eng)[id(mod)]
        e = functools.reduce(lambda x, p: x[int(p)] if p.isdigit() else getattr(x, p), name.split(".") if name else [], eng.nn)
        cache[id(mod)] = e
    return e


def exec_order(eng) -> dict:
    """{module path: (entry, exit)}: the order the inner model enters and leaves every module on a probe forward (the first call of
    a module that runs more than once). Measured once per engine, with plain torch hooks that are removed again."""
    order = eng.__dict__.get("_exec_order")
    if order is not None:
        return order
    order, n, hooks = {}, [0], []

    def enter(path):
        def f(mod, args):
            order.setdefault(path, [n[0], None])
            n[0] += 1
        return f

    def leave(path):
        def f(mod, args, out):
            if order[path][1] is None:
                order[path][1] = n[0]
            n[0] += 1
        return f
    paths = _paths(eng)
    for m in eng.hf.modules():
        if id(m) in paths:
            hooks += [m.register_forward_pre_hook(enter(paths[id(m)])), m.register_forward_hook(leave(paths[id(m)]))]
    try:
        ids = torch.zeros((1, 4), dtype=torch.long, device=eng.device)
        saved, spec = getattr(eng, "_pad_last", None), getattr(eng, "_kspec", None)
        if spec is not None:
            eng._kspec = {}  # the kernel dispatcher must not act on the probe
        try:
            with torch.no_grad():
                eng.base(input_ids=ids, attention_mask=torch.ones_like(ids))
        finally:
            eng._pad_last = saved
            if spec is not None:
                eng._kspec = spec
    finally:
        for h in hooks:
            h.remove()
    eng.__dict__["_exec_order"] = {k: tuple(v) for k, v in order.items()}
    return eng.__dict__["_exec_order"]


class NeverCalled(LabError):
    """An event names a module the forward never calls (e.g. fla's fused MLP kernel, which uses down_proj.weight without calling the module)."""


class Prog:
    """The reads and writes of one trace, issued in forward order (see the module docstring)."""

    def __init__(self, eng):
        self.eng = eng
        self.events: list[tuple] = []  # (sort key, insertion order, module, "in" | "out", fn)

    def _key(self, mod, kind):
        path = _paths(self.eng)[id(mod)]
        order = exec_order(self.eng)
        if path not in order:
            raise NeverCalled(f"the module {path} is never called by the forward pass")
        return order[path][0 if kind == "in" else 1]

    def on_input(self, mod, fn):
        self.events.append((self._key(mod, "in"), len(self.events), mod, "in", fn))

    def on_output(self, mod, fn):
        self.events.append((self._key(mod, "out"), len(self.events), mod, "out", fn))

    def on_inputs(self, mod, fn):
        """fn(args, kwargs) on everything the module is called with (read-only)."""
        self.events.append((self._key(mod, "in"), len(self.events), mod, "ins", fn))

    def run(self, tracer=None):
        """Inside a trace body: visit the events in forward order."""
        for _, _, mod, kind, fn in sorted(self.events, key=lambda e: e[:2]):
            env = envoy(self.eng, mod)
            if kind == "ins":
                r = fn(*env.inputs)
            elif kind == "in":
                r = fn(env.input)
                if r is not None and r is not STOP:
                    env.input = r
            else:
                r = fn(env.output)
                if r is not None and r is not STOP:
                    env.output = r
            if r is STOP:
                tracer.stop()
                return


def act(o):
    """The activation of a module output: the output itself, or the first element of a tuple."""
    return o[0] if isinstance(o, tuple) else o


# ---------------------------------------------------------------------------------------------------- the standard sites
def apply_site_ivs(h: torch.Tensor, items: list, out=None):
    """Interventions on a [B, T, d] residual / attn / mlp output, in place (`out`: the module's output tuple, for RWKV-7's v_first)."""
    for i, iv in items:
        p = iv["pos_t"]
        k = iv["kind"]
        if k == "steer":
            h[i, p] += iv["vec"].to(h.dtype)
        elif k in ("patch", "mean"):
            h[i, p] = iv["val"].to(h.dtype)
            if "vf" in iv:
                out[3][i, p] = iv["vf"].to(out[3].dtype)
        elif k == "subpatch":  # swap the component in span(Q); keep dst's orthogonal complement
            x, Q = h[i, p].float(), iv["Q"].float()
            h[i, p] = (x + ((iv["val"].float() - x) @ Q) @ Q.T).to(h.dtype)
        elif k == "zero":
            h[i, p] = 0
        elif k == "scale":
            h[i, p] *= iv["factor"]
        elif k == "leace":
            from .ops_erase import leace_apply
            h[i, p] = leace_apply(h[i, p], iv["eraser"]).to(h.dtype)


def apply_head_ivs(zz: torch.Tensor, items: list):
    """Interventions on o_proj's input viewed as [B, T, H, hd], in place."""
    for i, iv in items:
        p, hh = iv["pos_t"], iv["head"]
        k = iv["kind"]
        if k == "zero":
            zz[i, p, hh] = 0
        elif k in ("patch", "mean"):
            zz[i, p, hh] = iv["val"].to(zz.dtype)
        elif k == "scale":
            zz[i, p, hh] *= iv["factor"]


def _delta_fn(apply_delta, items, xin):
    def fn(o):
        apply_delta(xin["x"], o, items)  # in place on the Linear's output
    return fn


def plan(eng, ivs_per_row, capture=None, got=None) -> Prog:
    """The Prog of a forward: the site ivs (kernel ivs aside), then the captures of `capture` = {site: [layers]} into `got`."""
    prog = Prog(eng)
    for add in eng.__dict__.get("_ambient", ()):  # reads / writes an op keeps in force over every forward it makes (before the ivs, like hooks installed first)
        add(prog)
    by_site: dict[tuple, list] = {}
    by_lin: dict[str, list] = {}
    for i, ivs in enumerate(ivs_per_row):
        for iv in ivs:
            if iv["kind"] == "delta":  # a weight diff as an activation intervention on a Linear's output (ops_delta.py)
                by_lin.setdefault(iv["module"], []).append((i, iv))
            elif iv["kind"] not in KERNEL_KINDS:
                by_site.setdefault((iv["site"], iv["layer"]), []).append((i, iv))
    for name, items in by_lin.items():
        from .ops_delta import apply_delta

        lin, xin = eng.hf.get_submodule(name), {}
        prog.on_input(lin, store(xin, "x", tensor=lambda z: z))
        prog.on_output(lin, _delta_fn(apply_delta, items, xin))
    for (site, l), items in by_site.items():
        if site == "head":
            prog.on_input(eng._oproj(l), lambda z, l=l, items=items: apply_head_ivs(z.view(z.shape[0], z.shape[1], *eng.arch.heads[l]), items))
        else:
            prog.on_output(eng._site_mod(site, l), lambda o, items=items: apply_site_ivs(act(o), items, o))
    for site, Ls in (capture or {}).items():
        if site.startswith("k:"):  # kernel arguments / output: recorded by the dispatcher (ops_state.py)
            continue
        for l in eng._site_layers(site) if site == "final_norm" else Ls:
            if site == "head":
                prog.on_input(eng._oproj(l), lambda z, l=l: got["head"].__setitem__(
                    l, z.detach().float().cpu().view(z.shape[0], z.shape[1], *eng.arch.heads[l])))
            elif site == "mlp_hidden":  # the down_proj input
                prog.on_input(eng._site_mod(site, l), lambda x, l=l: got[site].__setitem__(l, x.detach().float().cpu()))
            elif site == "attnw":  # attention weights: the mixer's second output
                prog.on_output(eng._site_mod(site, l), lambda o, l=l: got[site].__setitem__(l, o[1].detach().half().cpu()))
            elif site == "vfirst":  # RWKV-7: the second inter-block stream (4th element of the block output)
                prog.on_output(eng._site_mod(site, l), lambda o, l=l: got[site].__setitem__(l, o[3].detach().float().cpu()))
            else:
                prog.on_output(eng._site_mod(site, l), lambda o, site=site, l=l: got[site].__setitem__(l, act(o).detach().float().cpu()))
    return prog


def forward(eng, prog: Prog, **kw):
    """One trace of the inner model on `kw` (input_ids, attention_mask, position_ids, past_key_values, ...) with the Prog applied;
    returns the model's output (last_hidden_state, past_key_values)."""
    env, res = envoy(eng, eng.base), {}
    with env.trace(**kw) as tracer:
        prog.run(tracer)
        res["out"] = env.output
    return res.get("out")  # (absent when an event stopped the trace)


def read_input(eng, mod, **kw):
    """The first input of `mod` (detached, float32, cpu) over one forward of the inner model on `kw` (None if it is never called)."""
    got = {}
    prog = Prog(eng)
    try:
        prog.on_input(mod, lambda x: (got.__setitem__("x", x.detach().float().cpu()), STOP)[1])
    except NeverCalled:
        return None
    forward(eng, prog, **kw)
    return got.get("x")


# ---------------------------------------------------------------------------------------------------- small event fns
def store(into: dict, key, *, detach: bool = False, retain: bool = False, tensor=act):
    """Event fn that files the activation (the tensor of an output, or an input tensor) under into[key]; detach: a detached copy of
    the reference (float32 cpu is the caller's business); retain: keep its gradient (`.grad` after backward). Returns None."""
    def fn(x):
        t = tensor(x)
        if retain:
            t.retain_grad()
        into[key] = t.detach() if detach else t
    return fn


def need_grad(x):
    """Event fn on the embedding output: make it a gradient leaf (as the engine's grad passes always did)."""
    act(x).requires_grad_(True)


def fresh_leaf(x):
    """Event fn on the embedding output: replace it with a detached leaf that requires grad."""
    return act(x).detach().requires_grad_(True)

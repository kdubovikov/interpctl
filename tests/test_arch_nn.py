"""The nnterp-based module description (arch.describe) is the same interface the ops always used: for every laptop-buildable
family the module paths, layer kinds, head geometry, cache sizes and capability flags equal the ones recorded before the
migration (tests/_ref/describe_golden.json, written by `python tests/test_arch_nn.py --write` on the pre-migration code)."""

import json
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("nnterp")
from interpctl import support  # noqa: E402

GOLD = Path(__file__).parent / "_ref" / "describe_golden.json"
FAMS = ["qwen3", "gemma2", "llama", "qwen3next_linear", "mamba2", "qwen35_hybrid"]


def _name(e, mod):
    return None if mod is None else next(n for n, m in e.hf.named_modules() if m is mod)


def dump(e) -> dict:
    a = e.arch
    return {
        "family": a.family, "kind": a.kind, "paths": a.paths, "heads": a.heads, "kv": a.kv, "H": a.H, "hd": a.hd, "KV": a.KV,
        "hybrid": a.hybrid, "L": a.L, "d": a.d, "reuse_reason": a.reuse_reason, "flags": vars(a.flags),
        "row_cache_bytes": [a.row_cache_bytes(t) for t in (1, 17, 100)],
        "base": _name(e, a.base), "embed": _name(e, a.embed), "final_norm": _name(e, a.final_norm), "layers": _name(e, a.layers),
        "mixer": [_name(e, m) for m in a.mixer], "oproj": [_name(e, m) for m in a.oproj], "mlp": [_name(e, m) for m in a.mlp],
        "ln_attn": [_name(e, m) for m in a.ln_attn], "ln_mlp": [_name(e, m) for m in a.ln_mlp],
    }


def _engine(fam):
    return support.engine_for(fam, tempfile.mkdtemp())


@pytest.mark.parametrize("fam", FAMS)
def test_describe_matches_golden(fam):
    got = json.loads(json.dumps(dump(_engine(fam))))
    assert got == json.loads(GOLD.read_text())[fam]


if __name__ == "__main__" and "--write" in sys.argv:
    GOLD.write_text(json.dumps({f: dump(_engine(f)) for f in FAMS}, indent=1, sort_keys=True))


# families nnterp standardizes that the lab never had an adapter for: the layout flags that decide which ops they refuse
NEW_FLAGS = {  # fam: (separate_qkv, input_norm, rope_positions, hf_attention, head_math, token_embed_input)
    "mistral": (True, True, True, True, True, True), "qwen2": (True, True, True, True, True, True),
    "phi3": (False, True, True, True, False, True), "olmo2": (True, False, True, True, False, True),
    "gpt2": (False, True, False, False, False, False),
}


@pytest.mark.parametrize("fam", list(NEW_FLAGS))
def test_describe_new_families(fam):
    e = _engine(fam)
    f = e.arch.flags
    assert (f.separate_qkv, f.input_norm, f.rope_positions, f.hf_attention, f.head_math, f.token_embed_input) == NEW_FLAGS[fam]
    assert e.arch.family == "hf_softmax" and set(e.arch.kind) == {"softmax"} and all(m is not None for m in e.arch.mixer + e.arch.oproj)

"""Usability fixes seen by agents on a remote server: edit_export / edit_import paths and inline files, dir_lda projections in
dir_project's units, dataset_eval / edit_eval per_item completeness, edit_rollback keep_open. Random tiny Qwen3 on CPU; ops are
called directly."""

import base64
import json

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import CELLS, two_by_two

M1 = {"suffix": "", "a": " up", "b": " down"}
O17 = "model.layers.2.self_attn.o_proj.weight"


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", dtype="float32", workdir=str(tmp_path_factory.mktemp("lab_usab")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "a")
    return e


@pytest.fixture(autouse=True)
def clean(eng):
    yield
    if eng._edit is not None:
        eng.op_edit_rollback(eng._edit["name"])
    eng.op_weights_reset()


def snap(e):
    return {k: v.detach().clone() for k, v in e.hf.named_parameters()}


def same(e, s):
    return all(torch.equal(v, s[k]) for k, v in e.hf.named_parameters())


def _session(e, name="u"):
    e.op_edit_begin(name)
    e.op_edit_apply(name, "scale", "down_proj", layer=1, rows=[3, 5], factor=0.5)
    e.op_edit_apply(name, "rank1", "q_proj", layer=0, head=2, u="random", v="random", norm=0.3, seed=1)


# ------------------------------------------------------------------ 1. edit_export / edit_import paths
def test_export_relative_name_goes_under_workdir_edits_and_is_inline(eng):
    _session(eng)
    r = eng.op_edit_export("u", "fact1")
    d = eng.workdir / "edits" / "fact1"
    assert r["path"] == str(d.resolve()) and (d / "manifest.json").exists()
    assert r["files"] == ["manifest.json", "diffs.safetensors"] and r["inlined"]  # tiny: inlined by default
    for f in r["files"]:
        assert base64.b64decode(r["files_b64"][f]) == (d / f).read_bytes()
    assert json.loads(base64.b64decode(r["files_b64"]["manifest.json"]))["session"] == "u"
    with pytest.raises(Exception, match="overwrite=true"):
        eng.op_edit_export("u", "fact1")
    assert "files_b64" not in eng.op_edit_export("u", "fact1", overwrite=True, inline=False)
    assert not eng.op_edit_export("u", "fact1", overwrite=True, inline=False)["inlined"]
    assert eng.op_edit_export("u", "fact1", overwrite=True, inline=True)["inlined"]


def test_export_auto_inline_threshold(eng, monkeypatch):
    import interpctl.ops_edit as oe

    _session(eng)
    monkeypatch.setattr(oe, "INLINE_AUTO", 10)  # smaller than any export
    assert not eng.op_edit_export("u", "big")["inlined"]
    assert eng.op_edit_export("u", "big", overwrite=True, inline=True)["inlined"]
    monkeypatch.setattr(oe, "INLINE_MAX", 10)
    with pytest.raises(Exception, match="inline limit"):
        eng.op_edit_export("u", "big", overwrite=True, inline=True)


def test_export_unwritable_absolute_path_is_a_clear_laberror(eng):
    from interpctl.engine import LabError

    _session(eng)
    for bad in ("/dev/null/laptop/edit1", "/proc/1/nope/edit1"):
        with pytest.raises(LabError, match="server") as ei:
            eng.op_edit_export("u", bad)
        assert "relative name" in str(ei.value) and not isinstance(ei.value, PermissionError)
    with pytest.raises(LabError, match=r"'\.\.'"):
        eng.op_edit_export("u", "../escape")
    with pytest.raises(LabError, match="inline must be"):
        eng.op_edit_export("u", "x", inline="yes")


def test_import_by_relative_name_and_by_inline_files(eng, tmp_path):
    _session(eng)
    edited = snap(eng)
    ex = eng.op_edit_export("u", "rt")
    eng.op_edit_rollback("u")
    r = eng.op_edit_import("rt")  # same name as the export gave
    assert r["reproduced"] and same(eng, edited)
    eng.op_edit_rollback("u")
    base = snap(eng)
    r = eng.op_edit_import(files_b64=ex["files_b64"], name="viainline")  # a client that only has the bytes
    assert r["reproduced"] and r["session"] == "viainline" and same(eng, edited)
    eng.op_edit_rollback("viainline")
    assert same(eng, base)
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="files_b64 needs"):
        eng.op_edit_import(files_b64={"manifest.json": ex["files_b64"]["manifest.json"]})
    with pytest.raises(LabError, match="path= .* or files_b64"):
        eng.op_edit_import()
    with pytest.raises(LabError, match="no manifest.json"):
        eng.op_edit_import("does_not_exist")


def test_edit_ivs_and_lora_src_take_the_same_relative_name(eng):
    _session(eng)
    eng.op_edit_export("u", "srcname")
    eng.op_edit_rollback("u")
    assert eng.op_edit_ivs(src="srcname")["n"] >= 1


def test_cli_saves_inline_files_and_loads_them_back(eng, tmp_path):
    from interpctl import cli

    _session(eng)
    args = {"name": "u", "path": "viacli", "save_to": str(tmp_path / "local")}
    save_to = cli._local_files("edit_export", args)
    assert save_to == str(tmp_path / "local") and args == {"name": "u", "path": "viacli", "inline": True}
    res = eng.call("edit_export", args)
    cli._save_files(res, save_to)
    assert "files_b64" not in res and res["saved_to"] == str(tmp_path / "local")
    assert (tmp_path / "local" / "manifest.json").exists() and (tmp_path / "local" / "diffs.safetensors").stat().st_size == res["bytes"]
    eng.op_edit_rollback("u")
    imp = {"load_from": str(tmp_path / "local")}
    assert cli._local_files("edit_import", imp) is None
    assert set(imp) == {"files_b64"}
    assert eng.call("edit_import", imp)["reproduced"]
    assert cli._local_files("dir_lda", {"save_to": "x"}) is None  # other ops are untouched


# ------------------------------------------------------------------ 2. dir_lda units
def test_dir_lda_projections_are_in_dir_project_units(eng):
    pos, neg = ["a_TT", "a_TF"], ["a_FT", "a_FF"]
    r = eng.op_dir_lda("lda_u", pos, neg, 2, lam=0.3)
    assert r["norm"] > 0
    assert abs(r["norm"] - 1.0) > 1e-3  # raw w is not unit, so the old numbers were in other units
    pj = eng.op_dir_project("lda_u", pos + neg, 2)
    assert r["proj_pos"] == pytest.approx(np.mean([pj[n] for n in pos]), rel=1e-4, abs=1e-5)  # one position per context
    assert r["proj_neg"] == pytest.approx(np.mean([pj[n] for n in neg]), rel=1e-4, abs=1e-5)
    assert r["threshold"] == pytest.approx(0.5 * (r["proj_pos"] + r["proj_neg"]), rel=1e-4, abs=1e-6)
    assert r["margin"] == pytest.approx(r["proj_pos"] - r["proj_neg"], rel=1e-4, abs=1e-6) and r["margin"] > 0
    # the threshold read from dir_lda classifies the contexts through dir_project exactly as train_acc says
    acc = 0.5 * (np.mean([pj[n] > r["threshold"] for n in pos]) + np.mean([pj[n] <= r["threshold"] for n in neg]))
    assert acc == pytest.approx(r["train_acc"])
    # raw numbers are the same on w (scaled by its norm)
    assert r["raw_proj_pos"] == pytest.approx(r["proj_pos"] * r["norm"], rel=1e-4)
    assert r["raw_threshold"] == pytest.approx(r["threshold"] * r["norm"], rel=1e-4)


# ------------------------------------------------------------------ 3. per_item completeness
def test_dataset_eval_returns_all_items_beyond_the_old_cap(eng):
    texts = [f"Item {k} of the list. Which way, up or down? Answer:" for k in range(600)]
    eng.op_dataset_add("big", items=texts, metric=M1)
    r = eng.op_dataset_eval("big", n_boot=5, batch=64)
    assert r["n_items"] == 600 == len(r["per_item"]) and r["per_item"][-1][0] == 599 and r["per_item_truncated"] is False
    v = np.load(r["array"])
    assert np.allclose([row[3] for row in r["per_item"]], v)
    eng.op_dataset_add("mid", items=texts[:12], metric=M1)  # an explicit limit: first rows, flag and total
    full = eng.op_dataset_eval("mid", n_boot=5)
    cut = eng.op_dataset_eval("mid", n_boot=5, per_item_limit=5)
    assert len(cut["per_item"]) == 5 and cut["per_item_truncated"] is True and cut["n_items"] == 12
    assert cut["per_item"] == full["per_item"][:5] and cut["mean"] == full["mean"]
    assert len(eng.op_dataset_eval("mid", n_boot=5, per_item_limit=0)["per_item"]) == 12
    from interpctl.engine import LabError

    for bad in (-1, 1.5, True):
        with pytest.raises(LabError, match="per_item_limit"):
            eng.op_dataset_eval("big", n_boot=5, per_item_limit=bad)  # refused before any forward


def test_edit_eval_per_item_limit_and_flags(eng):
    names = [f"a_{c}" for c in CELLS]
    eng.op_dataset_from_contexts("small", names, groups=list(CELLS))
    _session(eng)
    kw = dict(neutral=False, capability=False, generate=False, n_boot=5)
    r = eng.op_edit_eval("u", "small", **kw)["target"]["small"]
    assert r["n_items"] == r["n_defined"] and len(r["delta"]["per_item"]) == r["n_items"] and r["per_item_truncated"] is False
    r = eng.op_edit_eval("u", "small", control="random", per_item_limit=2, **kw)["target"]["small"]
    assert r["per_item_truncated"] is True and r["n_items"] == len(CELLS)
    assert len(r["delta"]["per_item"]) == 2 and len(r["control"]["delta"]["per_item"]) == 2


# ------------------------------------------------------------------ 4. edit_rollback keep_open
def test_rollback_keep_open_resets_and_leaves_an_empty_session(eng):
    from interpctl.engine import LabError

    s0 = snap(eng)
    _session(eng)
    assert not same(eng, s0)
    r = eng.op_edit_rollback("u", keep_open=True)
    assert r["bit_exact_base"] is True and r["closed"] is False and r["dropped_edits"] == 2 and r["remaining_edits"] == 0
    assert same(eng, s0) and eng._edit is not None and eng._edit["name"] == "u" and eng._edit["edits"] == []
    st = eng.op_edit_status("u")
    assert st["n_edits"] == 0 and st["n_differ"] == 0 and st["last_eval"] is None
    e = eng.op_edit_apply("u", "scale", "down_proj", layer=1, rows=[3, 5], factor=0.5)  # next trial, same session
    assert e["n_edits"] == 1 and e["id"] == 0 and not same(eng, s0)
    eng.op_edit_rollback("u", keep_open=True)
    assert same(eng, s0)
    # default is unchanged: ends the session, and the next edit call says so
    r = eng.op_edit_rollback("u")
    assert r["closed"] is True and eng._edit is None and same(eng, s0)
    with pytest.raises(LabError, match="no edit session is active"):
        eng.op_edit_apply("u", "scale", "down_proj", layer=1, rows=[3], factor=0.5)


def test_rollback_to_edit_ignores_keep_open(eng):
    _session(eng)
    r = eng.op_edit_rollback("u", to_edit=1, keep_open=True)
    assert r["remaining_edits"] == 1 and r["closed"] is False and len(eng._edit["edits"]) == 1

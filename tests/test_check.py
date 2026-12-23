"""`interpctl check` (support.check / summarize / probe_head_math, GET /check, serve --check) and the contributor path
(shrink_config, build_tiny, tiny_configs discovery, scripts/gen_support_matrix.py --add). Tiny random models on CPU only;
the configs come from transformers classes, never from the network."""

import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("transformers")
from interpctl import support  # noqa: E402
from interpctl.engine import LabError  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("trusted", "unverified", "refused", "failed", "not_checked")


def _engine(path, model="mock-tiny-qwen3"):
    from interpctl.engine import Engine

    try:
        return Engine(model, device="cpu", dtype="float32", workdir=str(path))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    return _engine(tmp_path_factory.mktemp("check"))


@pytest.fixture(scope="module")
def rep(eng):
    assert eng.allow_trace is False
    eng._hooks_before_check = support.n_hooks(eng)  # the engine's own permanent hooks (position ids)
    return support.check(eng)


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    from interpctl._util import MOCK_TOKENIZER

    try:
        return AutoTokenizer.from_pretrained(MOCK_TOKENIZER)
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


# ---------------------------------------------------------------------------------------------------- check
def test_report_shape(eng, rep):
    for k in ("model", "model_type", "family", "dtype", "device", "mode", "secs", "identities_judged", *GROUPS, "detail", "env"):
        assert k in rep, k
    assert (rep["model_type"], rep["family"], rep["dtype"], rep["mode"]) == ("qwen3", "hf_softmax", "float32", "quick")
    assert rep["identities_judged"] is True and "note" not in rep
    assert isinstance(rep["trusted"], list) and isinstance(rep["unverified"], list)
    # every registered op lands in exactly one group
    names = [set(rep[g]) for g in GROUPS]
    assert sum(len(n) for n in names) == len(set().union(*names)) == len(support.registry(eng))
    assert set(rep["not_checked"]) == {*support.QUICK_SKIP, "trace"}
    assert all(v == "not checked (full=true)" for k, v in rep["not_checked"].items() if k != "trace")
    assert "--allow-trace" in rep["not_checked"]["trace"]
    assert not rep["failed"], rep["failed"]
    assert {"run", "patch_sweep", "qk_attrib"} <= set(rep["trusted"]) and "info" in rep["unverified"]
    # refusals carry the reason and the alternative the message names
    assert rep["refused"]["kernel_sweep"]["alternative"] == "head_sweep / patch_sweep"
    assert "delta-rule" in rep["refused"]["kernel_sweep"]["reason"]
    assert {op: r["status"] for op, r in rep["detail"].items() if r["status"] == "ok"} == dict.fromkeys(rep["trusted"], "ok")
    json.loads(json.dumps(rep))  # JSON-serialisable as the server sends it


def test_check_leaves_a_fresh_session(eng, rep):
    assert support.used(eng) == [] and not eng.ctx and not eng.dirs and len(eng.cache) == 0
    assert not [k for k in support._LAZY if k in eng.__dict__]
    assert eng.allow_trace is False and eng._edit is None and not eng.orig_weights
    assert support.n_hooks(eng) == eng._hooks_before_check
    assert Path(eng.workdir).name.startswith("check") and eng.journal_path == Path(eng.workdir) / "journal.jsonl"
    log = [json.loads(x) for x in eng.journal_path.read_text().splitlines()]
    assert {x["op"] for x in log} == {"check"}  # the harness's own calls went to the scratch journal
    assert not (Path(eng.workdir) / "lenses").exists() and not (Path(eng.workdir) / "claims").exists()


def test_check_restores_allow_trace(eng, rep):
    eng.allow_trace = True
    try:
        r = support.check(eng, ops=["trace", "info"])
        assert eng.allow_trace is True
        assert r["detail"]["trace"]["status"] == "ran" and "trace" not in r["not_checked"]
    finally:
        eng.allow_trace = False
    r = support.check(eng, ops=["info"])
    assert eng.allow_trace is False and "trace" in r["not_checked"]


def test_check_refuses_a_used_session(eng, rep):
    eng.call("ctx_add", {"name": "mine", "text": "hello world"})
    try:
        with pytest.raises(LabError, match=r"fresh session.*contexts \['mine'\]"):
            support.check(eng)
        assert set(eng.ctx) == {"mine"}  # nothing touched
    finally:
        eng.ctx.clear()
    eng.call("edit_begin", {"name": "e1"})
    try:
        with pytest.raises(LabError, match="edit session 'e1'"):
            support.check(eng, ops=["info"])
        with pytest.raises(LabError, match="fresh session"):
            support.check(eng, head_math="probe")
    finally:
        eng.call("edit_rollback", {"name": "e1"})
    assert support.used(eng) == []


def test_check_statuses_equal_run_all(rep, tmp_path):
    e = _engine(tmp_path)
    ops = sorted(rep["detail"])
    res = support.run_all(e, ops)
    assert {op: r["status"] for op, r in res["ops"].items()} == {op: r["status"] for op, r in rep["detail"].items()}


def test_unjudged_dtype_reports_no_trusted(eng, rep):
    r = support.check(eng, judge=False, ops=["run", "patch_sweep", "info", "kernel_sweep"])
    assert r["identities_judged"] is False and "note" in r
    assert r["trusted"] == [] and r["unverified"] == ["info", "patch_sweep", "run"] and list(r["refused"]) == ["kernel_sweep"]
    assert "Identities not judged" in support.summarize(r)


def test_text_view(rep):
    s = support.summarize(rep)
    flat = " ".join(s.split())  # the text view wraps long lines
    assert s.startswith("interpctl check: mock-tiny-qwen3 (model_type qwen3, family hf_softmax), float32 on cpu, quick mode")
    for line in (f"Trusted ({len(rep['trusted'])}): ran, and its identity check held",
                 f"Unverified ({len(rep['unverified'])}): returned without error; nothing checked the numbers",
                 "Failed (0)", "  kernel_sweep: use head_sweep / patch_sweep", "not checked (full=true)"):
        assert " ".join(line.split()) in flat, line


def test_real_record_matches_support_real_format(rep):
    rec = support.real_record(rep)
    assert {"model", "family", "kinds", "device", "dtype", "ops", "job", "secs", "gpu", "torch", "when"} <= set(rec)
    assert rec["ops"] == rep["detail"] and rec["check_mode"] == "quick"
    assert support.real_tag("Qwen/Qwen3-1.7B") == "Qwen_Qwen3-1.7B"


def test_unknown_mode_and_ops(eng, rep):
    with pytest.raises(LabError, match="mode="):
        support.check(eng, mode="fast")
    with pytest.raises(LabError, match="unknown ops"):
        support.check(eng, ops=["nope"])
    with pytest.raises(LabError, match="head_math="):
        support.check(eng, head_math="on")


# ---------------------------------------------------------------------------------------------------- head_math probe
def test_probe_on_an_enabled_model(eng, rep):
    r = support.check(eng, head_math="probe")
    assert r["applies"] and r["enabled_now"] and r["passed"], r
    assert set(r["results"]) == set(support.HEAD_OPS) and eng.arch.flags.head_math is True
    assert support.used(eng) == []
    assert "Passed" in support.summarize(r)


def test_probe_switches_the_flag_back(tmp_path):
    """OLMo-2 has separate q/k/v/o and the HF attention interface but is not a head-math type (its q/k norms span all
    heads): the probe runs the five ops with the flag on, reports, and leaves the flag off."""
    e = support.engine_for("olmo2", str(tmp_path))
    assert e.arch.flags.head_math is False
    r = support.check(e, head_math="probe")
    assert r["applies"] is True and r["enabled_now"] is False and set(r["results"]) == set(support.HEAD_OPS)
    assert e.arch.flags.head_math is False and support.used(e) == []
    assert r["next_steps"] and isinstance(r["passed"], bool)
    with pytest.raises(LabError, match="re-implements the attention block by hand"):  # still refused outside the probe
        e.call("composition", {"top": 3})


def test_probe_does_not_apply_to_a_fused_qkv_model(tmp_path):
    e = support.engine_for("phi3", str(tmp_path))
    r = support.check(e, head_math="probe")
    assert r["applies"] is False and r["structure"]["separate_qkv"] is False and "Does not apply" in support.summarize(r)


# ---------------------------------------------------------------------------------------------------- server and CLI
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(tmp_path, check=None):
    from interpctl.server import serve

    port = _free_port()
    threading.Thread(target=serve, args=("mock-tiny-qwen3", "127.0.0.1", port, "cpu", "float32", str(tmp_path)),
                     kwargs={"no_token": True, "check": check}, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                pass
            if _cli(url, ["info"])[0] == 0:
                return url
        except OSError:
            pass
        time.sleep(0.2)
    raise RuntimeError("server did not start")


def _cli(url, argv):
    from interpctl import cli

    out, err = io.StringIO(), io.StringIO()
    old = os.environ.get("INTERPCTL_URL")
    os.environ["INTERPCTL_URL"] = url
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
    finally:
        if old is None:
            os.environ.pop("INTERPCTL_URL")
        else:
            os.environ["INTERPCTL_URL"] = old
    return code, out.getvalue(), err.getvalue()


def test_cli_check_on_demand_then_refused(tmp_path):
    url = _start(tmp_path)
    code, _, err = _cli(url, ["ctx_add", "name=a", "text=hello"])
    assert code == 0
    code, out, err = _cli(url, ["check"])
    assert code == 1 and "fresh session" in err and "serve --check" in err


def test_serve_check_caches_the_report(tmp_path):
    url = _start(tmp_path / "wd", check="quick")
    code, out, _ = _cli(url, ["ctx_add", "name=a", "text=hello"])  # a used session still gets the startup report
    assert code == 0
    code, out, _ = _cli(url, ["check"])
    assert code == 0
    rep = json.loads(out)
    assert rep["mode"] == "quick" and rep["model_type"] == "qwen3" and not rep["failed"]
    code, out, err = _cli(url, ["check", "--text", f"save={tmp_path / 'col'}/"])
    assert code == 0 and "Unverified (" in out and "nothing checked the numbers" in out
    saved = tmp_path / "col" / "real_mock-tiny-qwen3.json"
    assert saved.exists() and json.loads(saved.read_text())["ops"] == rep["detail"]
    code, _, err = _cli(url, ["check", "full=true"])  # a full run needs a fresh session, and this one is used now
    assert code == 1 and "fresh session" in err
    code, out, _ = _cli(url, ["help", "check"])
    assert code == 0 and "head_math=probe" in out


# ---------------------------------------------------------------------------------------------------- shrink_config
def test_shrink_dense_gqa(tok):
    from transformers import LlamaConfig

    c = support.shrink_config(LlamaConfig(hidden_size=2048, num_attention_heads=32, num_key_value_heads=8, head_dim=64,
                                          intermediate_size=8192, num_hidden_layers=16, max_position_embeddings=131072,
                                          tie_word_embeddings=True), tok, source="x/llama", about="dense")
    assert (c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"],
            c["intermediate_size"]) == (64, 4, 4, 2, 16, 128)
    assert c["vocab_size"] == len(tok) and c["pad_token_id"] == tok.pad_token_id and c["eos_token_id"] == tok.eos_token_id
    assert c["max_position_embeddings"] == 4096 and c["tie_word_embeddings"] is True
    assert c["_source"] == "x/llama" and c["_about"] == "dense" and c["model_type"] == "llama"
    mha = support.shrink_config(LlamaConfig(num_attention_heads=32, num_key_value_heads=32), tok)
    assert mha["num_key_value_heads"] == 4 and mha["tie_word_embeddings"] is False


def test_shrink_sliding_window(tok):
    from transformers import MistralConfig, Qwen2Config

    assert support.shrink_config(MistralConfig(sliding_window=4096), tok)["sliding_window"] == 8
    assert support.shrink_config(MistralConfig(sliding_window=None), tok)["sliding_window"] is None
    off = support.shrink_config(Qwen2Config(use_sliding_window=False, sliding_window=32768), tok)
    assert off["sliding_window"] in (None, 32768) and set(off["layer_types"]) == {"full_attention"}


def test_shrink_multimodal_keeps_the_layer_mix(tok):
    from transformers import Gemma3Config

    raw = Gemma3Config().to_dict()
    c = support.shrink_config(raw, tok, source="g/gemma3")
    assert c["model_type"] == "gemma3_text" and c["_source_model_type"] == "gemma3"
    assert c["layer_types"] == ["sliding_attention"] * 3 + ["full_attention"]
    assert c["sliding_window"] == 8 and c["query_pre_attn_scalar"] == 16 and c["head_dim"] == 16
    assert c["tie_word_embeddings"] is Gemma3Config().get_text_config(decoder=True).tie_word_embeddings


def test_shrink_moe(tok):
    from transformers import Qwen3MoeConfig

    c = support.shrink_config(Qwen3MoeConfig(), tok)
    n = c.get("num_experts", c.get("num_local_experts"))  # transformers 5 writes Qwen3-MoE's num_experts as num_local_experts
    assert (n, c["num_experts_per_tok"], c["moe_intermediate_size"]) == (4, 2, 32)
    assert c["tie_word_embeddings"] is False and "quantization_config" not in c


def test_shrink_drops_quantization_and_refuses_remote_code(tok):
    from transformers import Qwen3Config

    raw = {**Qwen3Config(tie_word_embeddings=True).to_dict(), "quantization_config": {"quant_method": "fp8"}}
    c = support.shrink_config(raw, tok)
    assert "quantization_config" not in c and c["tie_word_embeddings"] is True
    with pytest.raises(ValueError, match="remote code"):
        support.shrink_config({**raw, "auto_map": {"AutoConfig": "configuration_x.XConfig"}}, tok)
    with pytest.raises(ValueError, match="does not know model_type"):
        support.shrink_config({"model_type": "no_such_model_type"}, tok)


def test_layer_mix():
    assert support._keep_mix(["s"] * 5 + ["f"], 4) == ["s", "s", "s", "f"]
    assert support._keep_mix(["l", "l", "l", "f"] * 6, 4) == ["l", "l", "l", "f"]
    assert support._keep_mix(["f"] * 28, 4) == ["f"] * 4


def test_build_tiny_from_a_registered_config(tok, tmp_path, monkeypatch):
    from transformers import Qwen3MoeConfig

    p = tmp_path / "cfgs" / "qwen3_moe.json"
    p.parent.mkdir()
    p.write_text(json.dumps(support.shrink_config(Qwen3MoeConfig(), tok, source="local", about="MoE")))
    monkeypatch.setitem(support.FAMILIES, "qwen3_moe", ("@tiny:qwen3_moe", ""))
    monkeypatch.setitem(support.TINY, "qwen3_moe", p)
    e = support.engine_for("qwen3_moe", str(tmp_path / "wd"))
    assert (e.L, e.d, e.hf.config.num_experts) == (4, 64, 4)
    with pytest.raises(ValueError, match="built-in family"):
        support.register_tiny("llama", p)
    with pytest.raises(ValueError, match="snake_case"):
        support.register_tiny("Bad-Name", p)


def test_tiny_configs_have_committed_results():
    """Every tiny_configs/<column>.json is a harness column and has its docs/bench/support/mock_<column>.json."""
    for p in sorted(support.TINY_DIR.glob("*.json")):
        assert support.FAMILIES.get(p.stem, ("",))[0] == f"@tiny:{p.stem}"
        assert (ROOT / "docs" / "bench" / "support" / f"mock_{p.stem}.json").exists(), (
            f"no results for {p.stem}: run scripts/gen_support_matrix.py --run {p.stem}")


# ---------------------------------------------------------------------------------------------------- --add end to end
def test_add_a_family_end_to_end(tok, tmp_path):
    """--add with a local config (a Gemma-3 multimodal config saved by transformers) into temp dirs: the tiny config, the
    harness results and the matrix are written there, and the summary names the outcome."""
    from transformers import Gemma3Config

    src = tmp_path / "src"
    Gemma3Config().save_pretrained(src)
    out, cfgs, matrix = tmp_path / "out", tmp_path / "cfgs", tmp_path / "matrix.md"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "HF_HUB_OFFLINE": "1"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_support_matrix.py"), "--add", f"gemma3t={src}",
                        "--about", "Gemma-3 text: 5 sliding layers per global one", "--out-dir", str(out), "--matrix",
                        str(matrix), "--config-dir", str(cfgs)], env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    cfg = json.loads((cfgs / "gemma3t.json").read_text())
    assert cfg["_source"] == str(src) and cfg["model_type"] == "gemma3_text"
    res = json.loads((out / "mock_gemma3t.json").read_text())
    assert res["family_col"] == "gemma3t" and set(res["ops"]) == set(support.registry(_engine_cls()))
    assert not [op for op, x in res["ops"].items() if x["status"] in ("crash", "broken", "check_error", "no_case")]
    text = matrix.read_text()
    assert "| `gemma3t` | Gemma-3 text: 5 sliding layers per global one | CPU |" in text
    assert "gemma3t (gemma3_text, from" in r.stdout and "Commit the three files" in r.stdout
    assert not (support.TINY_DIR / "gemma3t.json").exists()  # nothing written into the package


def _engine_cls():
    from interpctl.engine import Engine

    return Engine


# ---------------------------------------------------------------------------------------------------- review fixes
def _load_gen():
    import importlib.util

    spec = importlib.util.spec_from_file_location("gen_support_matrix_t", ROOT / "scripts" / "gen_support_matrix.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_add_validates_the_column_before_writing(tok, tmp_path, monkeypatch):
    """--add with a bad column name writes nothing; a failure after the config is written removes it again."""
    from transformers import LlamaConfig

    gen = _load_gen()
    src, cfgs = tmp_path / "src", tmp_path / "cfgs"
    LlamaConfig().save_pretrained(src)
    for bad, msg in (("Bad-Name", "snake_case"), ("llama", "built-in family")):
        with pytest.raises(SystemExit, match=msg):
            gen.add(f"{bad}={src}", None, cfgs)
        assert not (cfgs / f"{bad}.json").exists()

    def boom(fams):
        raise RuntimeError("harness failed")

    monkeypatch.setattr(gen, "run_local", boom)
    with pytest.raises(RuntimeError, match="harness failed"):
        gen.add(f"okcol={src}", None, cfgs)
    assert not (cfgs / "okcol.json").exists() and "okcol" not in support.FAMILIES and "okcol" not in support.TINY
    (cfgs / "okcol.json").write_text('{"old": 1}')  # an existing file is restored, not deleted
    with pytest.raises(RuntimeError):
        gen.add(f"okcol={src}", None, cfgs)
    assert json.loads((cfgs / "okcol.json").read_text()) == {"old": 1}
    for reg in (support.TINY, support.FAMILIES, support.ABOUT):
        reg.pop("okcol", None)


def test_bad_tiny_configs_warn_instead_of_raising(tmp_path, monkeypatch):
    d = tmp_path / "tc"
    d.mkdir()
    (d / "Bad-Name.json").write_text("{}")
    (d / "broken.json").write_text("{not json")
    (d / "llama.json").write_text("{}")
    monkeypatch.setenv("INTERPCTL_TINY_CONFIGS", str(d))
    fam = dict(support.FAMILIES)
    with pytest.warns(UserWarning) as w:
        support._discover_tiny()
    msgs = " ".join(str(x.message) for x in w)
    assert all(n in msgs for n in ("Bad-Name.json", "broken.json", "llama.json")) and "snake_case" in msgs
    assert support.FAMILIES == fam
    # the server module imports with such a directory configured
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "INTERPCTL_TINY_CONFIGS": str(d)}
    r = subprocess.run([sys.executable, "-c", "import interpctl.server, interpctl.support"], env=env, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "skipped tiny config" in r.stderr


def test_lstsq_no_grad_forward_keeps_exact_kernels(eng, rep, monkeypatch):
    """_lst_batch enters arch.grad_kernels only for the autograd forward (mode full), never for a no-grad one."""
    from interpctl import arch

    entered = []

    @contextlib.contextmanager
    def rec(a):
        entered.append(a.family)
        yield

    monkeypatch.setattr(arch, "grad_kernels", rec)
    ids = eng._enc("hello world, this is a test")
    plan = {"row": list(ids), "rp": len(ids) - 1, "kpos": [len(ids) - 1]}
    for mode in ("none", "direct"):
        eng._lst_batch([dict(plan)], mode=mode)
    assert entered == []
    eng._lst_batch([dict(plan)], tap_mod=eng.layers[0], mode="full")
    assert entered == [eng.arch.family]


def _start_with(tmp_path, **kw):
    from interpctl.server import serve

    port = _free_port()
    threading.Thread(target=serve, args=("mock-tiny-qwen3", "127.0.0.1", port, "cpu", "float32", str(tmp_path)), kwargs=kw,
                     daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        try:
            if _cli(url, ["info"])[0] == 0:
                return url
        except OSError:
            pass
        time.sleep(0.2)
    raise RuntimeError("server did not start")


def _get(url, path, tok):
    import urllib.request

    return json.load(urllib.request.urlopen(urllib.request.Request(url + path, headers={"X-Lab-Token": tok})))


def test_get_check_sets_the_callers_role_and_shares_the_cache(tmp_path, monkeypatch):
    """GET /check runs as the caller's role (not the last POST's); the cache is re-checked under the lock, a full report
    answers a quick request, and a quick run never replaces a cached full report."""
    import urllib.request

    monkeypatch.setenv("INTERPCTL_TOKEN", "admintok")
    runs = []

    def fake_check(e, mode="quick", head_math=None, **kw):
        runs.append((mode, e.role))
        time.sleep(0.3)
        return {"mode": mode, "n": len(runs)}

    monkeypatch.setattr(support, "check", fake_check)
    url = _start_with(tmp_path, roles={"viewer": "viewtok"})
    body = json.dumps({"op": "info", "args": {}}).encode()
    req = urllib.request.Request(url + "/call", body, {"Content-Type": "application/json", "X-Lab-Token": "viewtok"})
    assert json.load(urllib.request.urlopen(req))["ok"]  # the engine's role is now "viewer"
    got = []
    ts = [threading.Thread(target=lambda: got.append(_get(url, "/check?mode=full", "admintok")["result"])) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert runs == [("full", "admin")] and [g["n"] for g in got] == [1, 1]  # the second waited and took the cached report
    assert _get(url, "/check", "admintok")["result"] == {"mode": "full", "n": 1}  # quick request: the full report
    assert _get(url, "/check", "viewtok")["result"]["mode"] == "full" and len(runs) == 1


def test_get_check_quick_does_not_replace_full(tmp_path, monkeypatch):
    runs = []

    def fake_check(e, mode="quick", head_math=None, **kw):
        runs.append(mode)
        return {"mode": mode, "n": len(runs)}

    monkeypatch.setattr(support, "check", fake_check)
    url = _start_with(tmp_path, no_token=True)
    assert _get(url, "/check", "")["result"] == {"mode": "quick", "n": 1}
    assert _get(url, "/check?mode=full", "")["result"] == {"mode": "full", "n": 2}
    assert _get(url, "/check?mode=quick", "")["result"] == {"mode": "full", "n": 2} and runs == ["quick", "full"]


def _fake_rep(mode="quick", dtype="float32"):
    return {"model": "org/m-1", "family": "hf_softmax", "kinds": ["softmax"], "device": "cuda", "dtype": dtype, "mode": mode,
            "secs": 1.0, "identities_judged": dtype == "float32", "env": {"torch": "x", "gpu": None},
            "detail": {"info": {"op": "info", "status": "ran"}}}


def _cli_with(monkeypatch, argv, rep):
    """Run `interpctl check ...` against a canned GET /check reply; returns (code, out, err, number of requests)."""
    from interpctl import cli

    calls = []

    def urlopen(req):
        calls.append(req.full_url)
        return io.BytesIO(json.dumps({"ok": True, "result": rep}).encode())

    monkeypatch.setattr(cli.urllib.request, "urlopen", urlopen)
    code, out, err = _cli("http://127.0.0.1:1", ["check", *argv])
    return code, out, err, len(calls)


def test_cli_save_target(tmp_path, monkeypatch):
    f = tmp_path / "a" / "b" / "out.json"  # .json: a file, parents created
    code, _, err, n = _cli_with(monkeypatch, [f"save={f}"], _fake_rep())
    assert code == 0 and n == 1 and json.loads(f.read_text())["model"] == "org/m-1"
    d = tmp_path / "new" / "col"  # no suffix, no trailing separator: a directory, created
    code, _, err, n = _cli_with(monkeypatch, [f"save={d}"], _fake_rep())
    assert code == 0 and (d / "real_org_m-1.json").exists()
    (tmp_path / "plain").write_text("x")  # a file in the way: refused before the check runs
    code, _, err, n = _cli_with(monkeypatch, [f"save={tmp_path / 'plain' / 'x.json'}"], _fake_rep())
    assert code == 2 and n == 0 and "save=" in err
    (tmp_path / "dir.json").mkdir()
    code, _, err, n = _cli_with(monkeypatch, [f"save={tmp_path / 'dir.json'}"], _fake_rep())
    assert code == 2 and n == 0 and "is a directory" in err
    code, _, err, n = _cli_with(monkeypatch, [f"save={f}", "head_math=probe"], _fake_rep())
    assert code == 2 and n == 0


def test_cli_save_keeps_a_full_float32_column(tmp_path, monkeypatch):
    d = tmp_path / "support"
    code, *_ = _cli_with(monkeypatch, [f"save={d}"], _fake_rep("full"))
    target = d / "real_org_m-1.json"
    assert code == 0 and json.loads(target.read_text())["check_mode"] == "full"
    full = target.read_text()
    for rep_, why in ((_fake_rep("quick"), "quick mode"), (_fake_rep("full", "bfloat16"), "bfloat16")):
        code, out, err, _ = _cli_with(monkeypatch, [f"save={d}"], rep_)
        assert code == 1 and "not saved" in err and why in err and "force=true" in err and "partial" in err
        assert target.read_text() == full and json.loads(out)["mode"] == rep_["mode"]  # report still printed
    code, *_ = _cli_with(monkeypatch, [f"save={d}", "force=true"], _fake_rep("quick"))
    assert code == 0 and json.loads(target.read_text())["check_mode"] == "quick"
    code, *_ = _cli_with(monkeypatch, [f"save={d}"], _fake_rep("quick"))  # a partial file may be replaced freely
    assert code == 0
    # a support_real.py record (no check_mode: a full run) counts as complete
    target.write_text(json.dumps({"model": "org/m-1", "dtype": "float32", "ops": {"info": {"status": "ran"}}}))
    assert _cli_with(monkeypatch, [f"save={d}"], _fake_rep("quick"))[0] == 1


def test_setup_failure_leaves_no_temp_dir_and_a_fresh_session(eng, rep, tmp_path, monkeypatch):
    """setup() runs inside the try/finally of check / run_all / probe_head_math: a failing setup propagates, leaves no
    lab_support_ dir and a fresh session."""
    import tempfile

    def boom(e, ctx):
        raise RuntimeError("setup failed")

    monkeypatch.setattr(support, "lp_all", boom)
    before = set(Path(tempfile.gettempdir()).glob("lab_support_*"))
    for run in (lambda: support.check(eng, ops=["info"]), lambda: support.check(eng, head_math="probe"),
                lambda: support.run_all(eng, ["info"])):
        with pytest.raises(RuntimeError, match="setup failed"):
            run()
        eng.ctx.clear()  # run_all has no sandbox: drop the contexts setup added
        assert eng.arch.flags.head_math is True
    assert support.used(eng) == []
    assert set(Path(tempfile.gettempdir()).glob("lab_support_*")) == before


def test_gdn_torch_reference_is_the_pure_torch_rule(monkeypatch):
    import functools

    from transformers.models.qwen3_next import modeling_qwen3_next as mq

    from interpctl.recurrent import gdn

    fn = gdn.torch_reference()
    assert fn.__code__.co_filename == mq.__file__ and not hasattr(fn, "__wrapped__")

    def fla_kernel(*a, **k):  # what a hub dispatch would hand back
        raise AssertionError

    @functools.wraps(fla_kernel)
    def wrapper(*a, **k):
        return fla_kernel(*a, **k)

    wrapper.__module__ = mq.__name__
    monkeypatch.setattr(mq, "torch_chunk_gated_delta_rule", wrapper)
    with pytest.raises(RuntimeError, match="not the pure-torch function"):
        gdn.torch_reference()

"""The activation cache (Engine._cached) stays under its byte cap with LRU eviction by context, and eviction never
changes results: a capped run of mean ablations over many distinct contexts matches an uncapped run exactly."""

import pytest

from interpctl._util import MOCK_MODEL


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        return Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


def _run_all(eng, n):
    out = []
    for i in range(n):
        name = f"c{i}"
        eng.call("ctx_add", {"name": name, "text": f"Context number {i}: the box holds {i} red apples and a key.",
                             "metric": {"suffix": " Answer:", "a": " yes", "b": " no"}})
        r = eng.call("run", {"ctx": name, "ivs": [{"kind": "mean", "site": "resid", "layer": 1, "pos": "all",
                                                    "over": [name, "c0"]}]})
        out.append(r["metric_intervened"])
    return out


def test_cache_bounded_and_exact(eng):
    n = 6
    eng.cache.clear()
    eng.cache_bytes = 0  # uncapped
    ref = _run_all(eng, n)
    per_ctx = eng._cache_nbytes() / n  # all-layer resid of one context
    assert len({k[0] for k in eng.cache}) == n

    eng.cache.clear()
    eng.cache_bytes = 2.5 * per_ctx  # room for two contexts
    got = _run_all(eng, n)
    assert got == ref
    assert eng._cache_nbytes() <= eng.cache_bytes
    assert 1 <= len({k[0] for k in eng.cache}) <= 2
    info = eng.call("info", {})["cache"]
    assert info["entries"] == len(eng.cache) and info["gb"] <= info["cap_gb"]

    # a cap below one context still works: the context in use is never evicted
    eng.cache.clear()
    eng.cache_bytes = 1.0
    assert _run_all(eng, 3) == ref[:3]
    assert len({k[0] for k in eng.cache}) == 1

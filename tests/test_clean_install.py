"""Clean-install test: build the wheel, install it into a fresh virtual environment, and drive the installed `interpctl`
CLI against servers on two tiny random-weight models (Qwen3 and Gemma-2; no pretrained weights, only the Qwen3
tokenizer files, which must be in the HF cache or downloadable).

Slow (a fresh environment resolves and installs torch): opt in with

    INTERPCTL_CLEAN_INSTALL=1 pytest tests/test_clean_install.py -s

Uses `uv` when it is on PATH (fast, shares uv's cache), else `python -m venv` + pip. The same steps as a shell script:
scripts/clean_install_check.sh."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = [pytest.mark.slow, pytest.mark.clean_install,
              pytest.mark.skipif(not os.environ.get("INTERPCTL_CLEAN_INSTALL"), reason="set INTERPCTL_CLEAN_INSTALL=1")]


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    assert r.returncode == 0, f"{cmd} failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def venv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("clean")
    dist = tmp / "dist"
    uv = shutil.which("uv")
    if uv:
        _run([uv, "build", "--wheel", "--out-dir", str(dist), str(ROOT)])
    else:
        _run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(dist), str(ROOT)])
    wheel = next(dist.glob("interpctl-*.whl"))
    env_dir = tmp / "venv"
    py = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if uv:
        _run([uv, "venv", "-q", str(env_dir), "--python", f"{sys.version_info.major}.{sys.version_info.minor}"])
        _run([uv, "pip", "install", "-q", "--python", str(py), str(wheel)])
    else:
        _run([sys.executable, "-m", "venv", str(env_dir)])
        _run([str(py), "-m", "pip", "install", "-q", str(wheel)])
    exe = env_dir / ("Scripts/interpctl.exe" if os.name == "nt" else "bin/interpctl")
    assert exe.exists()
    return {"tmp": tmp, "py": py, "exe": str(exe), "wheel": wheel.name}


def _env(v, port):
    e = {k: val for k, val in os.environ.items() if not k.startswith(("INTERPCTL_", "LAB_", "VIRTUAL_ENV", "PYTHONPATH"))}
    e.update(INTERPCTL_URL=f"http://127.0.0.1:{port}", INTERPCTL_TOKEN_FILE=str(v["tmp"] / "token"),
             TOKENIZERS_PARALLELISM="false")
    return e


def _cli(v, env, *args):
    out = _run([v["exe"], *args], env=env, cwd=v["tmp"])
    return json.loads(out) if args[0] != "help" else out


@pytest.fixture(params=["mock-tiny-qwen3", "mock-tiny-gemma2"])
def server(request, venv):
    port = _free_port()
    env = _env(venv, port)
    log = open(venv["tmp"] / f"server_{request.param}.log", "w")
    p = subprocess.Popen([venv["exe"], "serve", "--model", request.param, "--port", str(port), "--device", "cpu",
                          "--workdir", str(venv["tmp"] / f"runs_{request.param}")], env=env, cwd=venv["tmp"],
                         stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while "interpctl server:" not in (venv["tmp"] / f"server_{request.param}.log").read_text():
        assert p.poll() is None, (venv["tmp"] / f"server_{request.param}.log").read_text()
        assert time.time() - t0 < 300, "server not ready after 300 s"
        time.sleep(0.5)
    yield request.param, env
    p.terminate()
    p.wait(30)
    log.close()


def test_installed_package_is_not_the_checkout(venv):
    out = _run([str(venv["py"]), "-c", "import interpctl, sys; print(interpctl.__file__)"], cwd=venv["tmp"])
    assert str(ROOT / "src") not in out and "site-packages" in out


def test_cli_without_server(venv):
    assert "interpctl serve" in _run([venv["exe"], "--help"])
    r = subprocess.run([venv["exe"], "info"], capture_output=True, text=True, env=_env(venv, _free_port()))
    assert r.returncode == 3 and "cannot reach" in r.stderr


def test_ops_through_the_cli(server, venv):
    model, env = server
    assert "head_sweep" in _cli(venv, env, "help") and "edit_check_inert" in _cli(venv, env, "help")
    # the token is enforced: a wrong one is refused
    bad = {**env, "INTERPCTL_TOKEN": "wrong"}
    r = subprocess.run([venv["exe"], "info"], capture_output=True, text=True, env=bad)
    assert r.returncode == 1 and "X-Lab-Token" in (r.stdout + r.stderr)
    info = _cli(venv, env, "info")
    metric = json.dumps({"suffix": "", "a": " yes", "b": " no"})
    _cli(venv, env, "ctx_add", "name=src", "text=The box holds a red apple. Question: is the apple red? Answer:", f"metric={metric}")
    _cli(venv, env, "ctx_add", "name=dst", "text=The box holds a green apple. Question: is the apple red? Answer:", f"metric={metric}")
    run = _cli(venv, env, "run", "ctx=dst")
    assert "metric" in run
    ps = _cli(venv, env, "patch_sweep", "src=src", "dst=dst", "site=resid", "precision=\"full\"")
    assert ps  # per-layer recovery
    hs = _cli(venv, env, "head_sweep", "src=src", "dst=dst")
    assert hs
    # weight edit + inertness check: zeroing one head's o_proj columns must change the forward pass
    _cli(venv, env, "edit_begin", "name=e1")
    a = _cli(venv, env, "edit_apply", "name=e1", "kind=scale", "param=o_proj", "layer=1", "head=0", "factor=0")
    assert a
    ci = _cli(venv, env, "edit_check_inert", "name=e1", 'ctxs=["dst"]')
    assert ci["inert"] is False
    _cli(venv, env, "edit_rollback", "name=e1")
    if model == "mock-tiny-gemma2":  # scaling a whole o_proj is cancelled by Gemma-2's post-attention RMSNorm
        _cli(venv, env, "edit_begin", "name=e2")
        _cli(venv, env, "edit_apply", "name=e2", "kind=scale", "param=o_proj", "layer=1", "factor=2.0")
        # tol 2e-3: on this tiny random model the norm's eps leaves a ~1e-3 residue (tests/test_lab_support.py)
        ci = _cli(venv, env, "edit_check_inert", "name=e2", 'ctxs=["dst"]', "tol=2e-3")
        assert ci["inert"] is True and ci["cancelled"] is True, ci
        _cli(venv, env, "edit_rollback", "name=e2")
    # trace is off by default
    r = subprocess.run([venv["exe"], "trace", "code=result=1"], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "disabled" in r.stderr
    assert isinstance(info, dict)

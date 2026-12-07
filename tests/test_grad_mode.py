"""Importing interpctl and running ops leaves the caller's autograd mode alone (the engine scopes no_grad per call)."""

import subprocess
import sys

import pytest
import torch

from interpctl._util import MOCK_MODEL


def test_import_keeps_grad_mode():
    """In a fresh interpreter: importing the engine does not switch autograd off."""
    code = "import torch, interpctl.engine; assert torch.is_grad_enabled(), 'importing interpctl.engine disabled autograd'"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_ops_keep_grad_mode(tmp_path):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    with torch.enable_grad():
        try:
            e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path))
        except OSError:
            pytest.skip("Qwen3 tokenizer not cached")
        assert torch.is_grad_enabled()
        e.call("ctx_add", {"name": "c", "text": "The box holds red apples and a key.",
                           "metric": {"suffix": " Answer:", "a": " yes", "b": " no"}})
        e.call("run", {"ctx": "c"})
        e.op_info()
        assert torch.is_grad_enabled(), "an op left autograd off"
        x = torch.ones(2, requires_grad=True)
        (x * 3).sum().backward()
        assert x.grad is not None

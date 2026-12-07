import pytest


@pytest.fixture(scope="session")
def tok():
    """The tiny models' tokenizer (tokenizer files only; never model weights)."""
    from transformers import AutoTokenizer

    from interpctl._util import MOCK_TOKENIZER

    return AutoTokenizer.from_pretrained(MOCK_TOKENIZER)

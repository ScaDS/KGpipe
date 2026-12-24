from types import SimpleNamespace

import pytest

from kgpipe_llm.common import api_utils


@pytest.mark.parametrize(
    "configured, expected", [("gpt-4.1", "gpt-4.1"), ("gemma3:27B", "gpt-5-mini")]
)
def test_token_count_picks_a_gpt_tokenizer(monkeypatch, configured, expected):
    seen = []

    def fake_encoding_for_model(name):
        seen.append(name)
        return SimpleNamespace(encode=lambda text: text.split())

    monkeypatch.setenv("DEFAULT_LLM_MODEL_NAME", configured)
    monkeypatch.setattr(api_utils, "encoding_for_model", fake_encoding_for_model)

    assert api_utils.get_token_count("Hello, world!") == 2
    assert seen == [expected]


@pytest.mark.services
def test_token_count_with_the_real_tokenizer():
    """tiktoken downloads its encoding file on first use."""
    assert api_utils.get_token_count("Hello, world!") > 0

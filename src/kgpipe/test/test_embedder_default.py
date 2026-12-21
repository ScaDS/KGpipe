from __future__ import annotations

import pytest

from kgpipe.util import embeddings


@pytest.fixture(autouse=True)
def fresh_embedder(monkeypatch):
    monkeypatch.setattr(embeddings, "embedder", None)
    monkeypatch.setenv("EMBED_CACHE_DISABLE", "1")
    yield
    embeddings.embedder = None


def test_sentence_transformer_is_the_default(monkeypatch) -> None:
    monkeypatch.delenv("EMBEDDER", raising=False)
    from kgpipe.util.embeddings.st_emb import SentenceTransformerEmbedder

    assert isinstance(embeddings.get_embedder(), SentenceTransformerEmbedder)


def test_empty_embedder_falls_back_to_the_default(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDER", "")
    from kgpipe.util.embeddings.st_emb import SentenceTransformerEmbedder

    assert isinstance(embeddings.get_embedder(), SentenceTransformerEmbedder)


def test_unknown_embedder_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDER", "nope")
    with pytest.raises(ValueError, match="Invalid embedder: nope"):
        embeddings.get_embedder()

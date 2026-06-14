# -*- coding: utf-8 -*-
"""p1-4：向量库 / Embedding 单例缓存。"""
from unittest.mock import MagicMock, patch

from rag import vector_store as vs


def test_get_embeddings_returns_same_instance():
    vs.reset_vector_store_cache()
    with patch.object(vs, "_create_embeddings") as mock_create:
        mock_create.side_effect = [MagicMock(name="emb1"), MagicMock(name="emb2")]
        a = vs.get_embeddings()
        b = vs.get_embeddings()
        assert a is b
        mock_create.assert_called_once()


def test_get_vector_store_returns_same_instance():
    vs.reset_vector_store_cache()
    fake_store = MagicMock(name="chroma")
    with patch.object(vs, "_load_chroma", return_value=fake_store) as mock_load:
        a = vs.get_vector_store()
        b = vs.get_vector_store()
        assert a is b is fake_store
        mock_load.assert_called_once()


def test_create_vector_store_updates_singleton():
    vs.reset_vector_store_cache()
    fake_store = MagicMock(name="new_chroma")
    with patch("rag.vector_store.Chroma") as mock_chroma:
        mock_chroma.from_documents.return_value = fake_store
        with patch.object(vs, "get_embeddings", return_value=MagicMock()):
            out = vs.create_vector_store([])
            assert out is fake_store
            assert vs.get_vector_store() is fake_store


def test_reset_clears_singleton():
    vs.reset_vector_store_cache()
    fake_store = MagicMock(name="chroma")
    with patch.object(vs, "_load_chroma", return_value=fake_store):
        vs.get_vector_store()
        vs.reset_vector_store_cache()
        with patch.object(vs, "_load_chroma", return_value=MagicMock(name="chroma2")) as mock_load:
            other = vs.get_vector_store()
            assert other is not fake_store
            mock_load.assert_called_once()

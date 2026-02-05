"""VectorStoreManager 单元测试"""
import os
import shutil
import tempfile
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document


class TestVectorStoreManager:
    """VectorStoreManager 测试类"""

    @pytest.fixture
    def mock_embeddings(self):
        """模拟 embeddings"""
        with patch("utils.vector_store.DashScopeEmbeddings") as mock:
            mock_instance = MagicMock()
            mock_instance.embed_documents.return_value = [[0.1] * 1536]
            mock_instance.embed_query.return_value = [0.1] * 1536
            mock.return_value = mock_instance
            yield mock_instance

    @pytest.fixture
    def temp_persist_dir(self):
        """创建临时持久化目录"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

    def test_init_empty_store(self, mock_settings, mock_embeddings, temp_persist_dir):
        """测试初始化空向量库"""
        mock_settings.persist_directory = temp_persist_dir

        from utils.vector_store import VectorStoreManager

        manager = VectorStoreManager(persist_directory=temp_persist_dir)

        assert manager.is_empty()
        assert manager.documents == []

    def test_add_documents(self, mock_settings, mock_embeddings, temp_persist_dir):
        """测试添加文档"""
        mock_settings.persist_directory = temp_persist_dir

        with patch("utils.vector_store.FAISS") as mock_faiss:
            mock_store = MagicMock()
            mock_faiss.from_documents.return_value = mock_store

            from utils.vector_store import VectorStoreManager

            manager = VectorStoreManager(persist_directory=temp_persist_dir)

            docs = [
                Document(page_content="测试文档1", metadata={"source": "test1"}),
                Document(page_content="测试文档2", metadata={"source": "test2"}),
            ]

            manager.add_documents(docs)

            assert len(manager.documents) == 2
            mock_faiss.from_documents.assert_called_once()

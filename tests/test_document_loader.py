"""DocumentLoader 单元测试"""
import os
import tempfile
from unittest.mock import patch, MagicMock

import pytest


class TestDocumentLoader:
    """DocumentLoader 测试类"""

    def test_load_txt_file(self, mock_settings, temp_txt_file):
        """测试加载 TXT 文件"""
        from utils.document_loader import DocumentLoader

        loader = DocumentLoader()
        docs = loader.load_file(temp_txt_file)

        assert len(docs) > 0
        assert all(hasattr(doc, "page_content") for doc in docs)
        assert all(hasattr(doc, "metadata") for doc in docs)

    def test_load_nonexistent_file(self, mock_settings):
        """测试加载不存在的文件"""
        from utils.document_loader import DocumentLoader, FileNotFoundError

        loader = DocumentLoader()

        with pytest.raises(FileNotFoundError):
            loader.load_file("/nonexistent/path/file.txt")

    def test_unsupported_format(self, mock_settings):
        """测试不支持的文件格式"""
        from utils.document_loader import DocumentLoader, UnsupportedFormatError

        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            temp_path = f.name

        try:
            loader = DocumentLoader()
            with pytest.raises(UnsupportedFormatError):
                loader.load_file(temp_path)
        finally:
            os.unlink(temp_path)

    def test_empty_file(self, mock_settings):
        """测试空文件"""
        from utils.document_loader import DocumentLoader

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write("")
            temp_path = f.name

        try:
            loader = DocumentLoader()
            docs = loader.load_file(temp_path)
            assert docs == []
        finally:
            os.unlink(temp_path)

    def test_custom_chunk_settings(self, mock_settings):
        """测试自定义分块设置"""
        from utils.document_loader import DocumentLoader

        loader = DocumentLoader(chunk_size=100, chunk_overlap=10)

        assert loader.chunk_size == 100
        assert loader.chunk_overlap == 10

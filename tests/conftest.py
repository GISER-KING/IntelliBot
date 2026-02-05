"""pytest 配置和共享 fixtures"""
import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

import pytest

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def mock_settings():
    """模拟配置"""
    with patch("config.get_settings") as mock:
        settings = MagicMock()
        settings.dashscope_api_key = "test-api-key"
        settings.model_name = "qwen-plus"
        settings.embedding_model = "text-embedding-v2"
        settings.temperature = 0.1
        settings.chunk_size = 500
        settings.chunk_overlap = 50
        settings.top_k = 3
        settings.score_threshold = 1.0
        settings.hybrid_search_enabled = True
        settings.bm25_weight = 0.3
        settings.vector_weight = 0.7
        settings.cache_enabled = True
        settings.cache_ttl = 3600
        settings.cache_max_size = 1000
        settings.log_level = "DEBUG"
        settings.log_file = None
        settings.log_format = "%(message)s"
        settings.langsmith_enabled = False
        settings.langsmith_api_key = ""
        settings.langsmith_project = "test"
        settings.persist_directory = "test_vectorstore"
        settings.max_expression_length = 100
        settings.max_query_length = 1000
        mock.return_value = settings
        yield settings


@pytest.fixture
def temp_txt_file():
    """创建临时 TXT 文件"""
    content = """这是一个测试FAQ文档。

问：产品价格是多少？
答：产品基础价格为100元。

问：如何退货？
答：请在7天内联系客服办理退货。
"""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write(content)
        temp_path = f.name

    yield temp_path

    # 清理
    if os.path.exists(temp_path):
        os.unlink(temp_path)

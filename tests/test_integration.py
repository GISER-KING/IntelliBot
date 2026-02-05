"""集成测试"""
import os
import tempfile
import shutil
from unittest.mock import MagicMock, patch

import pytest


class TestIntegration:
    """集成测试类"""

    @pytest.fixture
    def temp_dir(self):
        """创建临时目录"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

    @pytest.fixture
    def sample_faq_file(self, temp_dir):
        """创建示例 FAQ 文件"""
        content = """产品FAQ

问：产品价格是多少？
答：产品基础价格为100元，会员可享受9折优惠。

问：如何退货？
答：请在收到商品后7天内联系客服办理退货，需保持商品完好。

问：配送时间是多久？
答：一般情况下，订单会在3-5个工作日内送达。
"""
        file_path = os.path.join(temp_dir, "faq.txt")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return file_path

    def test_document_loading_pipeline(
        self, mock_settings, temp_dir, sample_faq_file
    ):
        """测试文档加载流水线"""
        from utils.document_loader import DocumentLoader

        loader = DocumentLoader()
        docs = loader.load_file(sample_faq_file)

        assert len(docs) > 0
        # 验证文档包含 FAQ 内容
        all_content = " ".join(doc.page_content for doc in docs)
        assert "产品价格" in all_content
        assert "退货" in all_content

    def test_cache_functionality(self, mock_settings):
        """测试缓存功能"""
        from utils.cache import LRUCache

        cache = LRUCache(max_size=3, ttl=3600)

        # 测试基本操作
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")

        assert cache.get("key1") == "value1"
        assert cache.get("key2") == "value2"
        assert cache.get("key3") == "value3"

        # 测试 LRU 淘汰
        cache.set("key4", "value4")
        # key1 应该被淘汰（因为 key2, key3 刚被访问过）
        stats = cache.stats()
        assert stats["size"] == 3

    def test_monitoring_metrics(self, mock_settings):
        """测试监控指标"""
        from utils.monitoring import PerformanceMetrics, track_latency

        metrics = PerformanceMetrics()

        # 记录请求
        metrics.record_request(0.1, success=True)
        metrics.record_request(0.2, success=True)
        metrics.record_request(0.3, success=False)

        stats = metrics.get_stats()

        assert stats["total_requests"] == 3
        assert stats["error_count"] == 1
        assert "33" in stats["error_rate"]  # 约 33%

    def test_health_check(self, mock_settings):
        """测试健康检查"""
        from utils.monitoring import health_check

        result = health_check()

        assert result["status"] == "healthy"
        assert "config" in result
        assert "metrics" in result
        assert result["config"]["model"] == "qwen-plus"

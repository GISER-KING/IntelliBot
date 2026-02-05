"""监控模块 - LangSmith 集成和性能指标"""
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PerformanceMetrics:
    """性能指标收集器"""
    total_requests: int = 0
    total_latency: float = 0.0
    error_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    latency_history: list = field(default_factory=list)

    def record_request(self, latency: float, success: bool = True):
        """记录请求指标"""
        self.total_requests += 1
        self.total_latency += latency
        self.latency_history.append(latency)
        if not success:
            self.error_count += 1

        # 只保留最近1000条记录
        if len(self.latency_history) > 1000:
            self.latency_history = self.latency_history[-1000:]

    def record_cache(self, hit: bool):
        """记录缓存命中"""
        if hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        avg_latency = (
            self.total_latency / self.total_requests
            if self.total_requests > 0 else 0
        )
        cache_total = self.cache_hits + self.cache_misses
        cache_hit_rate = (
            self.cache_hits / cache_total if cache_total > 0 else 0
        )

        return {
            "total_requests": self.total_requests,
            "average_latency_ms": round(avg_latency * 1000, 2),
            "error_count": self.error_count,
            "error_rate": f"{self.error_count / self.total_requests:.2%}"
                if self.total_requests > 0 else "0%",
            "cache_hit_rate": f"{cache_hit_rate:.2%}",
        }


# 全局指标实例
_metrics: Optional[PerformanceMetrics] = None


def get_metrics() -> PerformanceMetrics:
    """获取全局指标实例"""
    global _metrics
    if _metrics is None:
        _metrics = PerformanceMetrics()
    return _metrics


@contextmanager
def track_latency(operation: str = "request"):
    """跟踪操作延迟的上下文管理器"""
    metrics = get_metrics()
    start_time = time.time()
    success = True

    try:
        yield
    except Exception as e:
        success = False
        logger.error(f"{operation} 失败: {str(e)}")
        raise
    finally:
        latency = time.time() - start_time
        metrics.record_request(latency, success)
        logger.debug(f"{operation} 完成，耗时: {latency*1000:.2f}ms")


def setup_langsmith():
    """配置 LangSmith 追踪"""
    settings = get_settings()

    if not settings.langsmith_enabled:
        logger.info("LangSmith 追踪未启用")
        return False

    if not settings.langsmith_api_key:
        logger.warning("LangSmith API Key 未配置")
        return False

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project

    logger.info(f"LangSmith 追踪已启用，项目: {settings.langsmith_project}")
    return True


def health_check() -> Dict[str, Any]:
    """健康检查端点"""
    settings = get_settings()
    metrics = get_metrics()

    return {
        "status": "healthy",
        "version": "1.0.0",
        "config": {
            "model": settings.model_name,
            "embedding_model": settings.embedding_model,
            "hybrid_search": settings.hybrid_search_enabled,
            "cache_enabled": settings.cache_enabled,
            "langsmith_enabled": settings.langsmith_enabled,
        },
        "metrics": metrics.get_stats(),
    }

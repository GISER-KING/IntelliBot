"""缓存模块 - 提供查询缓存和 Embedding 缓存"""
import hashlib
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class LRUCache:
    """LRU 缓存实现，支持 TTL"""

    def __init__(self, max_size: int = 1000, ttl: int = 3600):
        """
        初始化 LRU 缓存

        Args:
            max_size: 最大缓存条目数
            ttl: 缓存过期时间（秒）
        """
        self.max_size = max_size
        self.ttl = ttl
        self._cache: OrderedDict[str, Tuple[Any, float]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def _generate_key(self, *args, **kwargs) -> str:
        """生成缓存键"""
        key_str = str(args) + str(sorted(kwargs.items()))
        return hashlib.md5(key_str.encode()).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        """获取缓存值"""
        if key not in self._cache:
            self._misses += 1
            return None

        value, timestamp = self._cache[key]

        # 检查是否过期
        if time.time() - timestamp > self.ttl:
            del self._cache[key]
            self._misses += 1
            logger.debug(f"缓存过期: {key[:8]}...")
            return None

        # 移动到末尾（最近使用）
        self._cache.move_to_end(key)
        self._hits += 1
        logger.debug(f"缓存命中: {key[:8]}...")
        return value

    def set(self, key: str, value: Any) -> None:
        """设置缓存值"""
        # 如果已存在，先删除
        if key in self._cache:
            del self._cache[key]
        # 如果超出容量，删除最旧的
        elif len(self._cache) >= self.max_size:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
            logger.debug(f"缓存淘汰: {oldest_key[:8]}...")

        self._cache[key] = (value, time.time())
        logger.debug(f"缓存设置: {key[:8]}...")

    def clear(self) -> None:
        """清空缓存"""
        self._cache.clear()
        logger.info("缓存已清空")

    def stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{hit_rate:.2%}"
        }


class QueryCache:
    """查询结果缓存"""

    def __init__(self):
        settings = get_settings()
        self.enabled = settings.cache_enabled
        self._cache = LRUCache(
            max_size=settings.cache_max_size,
            ttl=settings.cache_ttl
        )

    def get_cached_results(
        self, query: str, search_type: str = "hybrid"
    ) -> Optional[List[Any]]:
        """获取缓存的查询结果"""
        if not self.enabled:
            return None
        key = self._cache._generate_key(query, search_type)
        return self._cache.get(key)

    def cache_results(
        self, query: str, results: List[Any], search_type: str = "hybrid"
    ) -> None:
        """缓存查询结果"""
        if not self.enabled:
            return
        key = self._cache._generate_key(query, search_type)
        self._cache.set(key, results)

    def stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        return self._cache.stats()


class EmbeddingCache:
    """Embedding 缓存"""

    def __init__(self):
        settings = get_settings()
        self.enabled = settings.cache_enabled
        self._cache = LRUCache(
            max_size=settings.cache_max_size * 2,
            ttl=settings.cache_ttl * 2
        )

    def get_embedding(self, text: str) -> Optional[List[float]]:
        """获取缓存的 embedding"""
        if not self.enabled:
            return None
        key = self._cache._generate_key(text)
        return self._cache.get(key)

    def cache_embedding(self, text: str, embedding: List[float]) -> None:
        """缓存 embedding"""
        if not self.enabled:
            return
        key = self._cache._generate_key(text)
        self._cache.set(key, embedding)

    def stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        return self._cache.stats()


# 全局缓存实例
_query_cache: Optional[QueryCache] = None
_embedding_cache: Optional[EmbeddingCache] = None


def get_query_cache() -> QueryCache:
    """获取查询缓存单例"""
    global _query_cache
    if _query_cache is None:
        _query_cache = QueryCache()
    return _query_cache


def get_embedding_cache() -> EmbeddingCache:
    """获取 Embedding 缓存单例"""
    global _embedding_cache
    if _embedding_cache is None:
        _embedding_cache = EmbeddingCache()
    return _embedding_cache

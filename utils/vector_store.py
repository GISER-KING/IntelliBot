"""FAISS 向量存储管理模块 - 支持混合检索和缓存"""
import os
from typing import List, Optional, Tuple

import jieba
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from config import get_settings
from utils.cache import get_embedding_cache, get_query_cache
from utils.logger import get_logger

logger = get_logger(__name__)


class VectorStoreError(Exception):
    """向量存储异常基类"""
    pass


class VectorStoreManager:
    """向量存储管理器，使用 FAISS 和 DashScope Embeddings，支持混合检索"""

    def __init__(
        self,
        persist_directory: str = None,
        embedding_model: str = None
    ):
        settings = get_settings()
        self.persist_directory = persist_directory or settings.persist_directory
        self.embedding_model = embedding_model or settings.embedding_model
        self.hybrid_enabled = settings.hybrid_search_enabled
        self.bm25_weight = settings.bm25_weight
        self.vector_weight = settings.vector_weight

        self.embeddings = DashScopeEmbeddings(model=self.embedding_model)
        self.vector_store: Optional[FAISS] = None
        self.bm25: Optional[BM25Okapi] = None
        self.documents: List[Document] = []

        self._query_cache = get_query_cache()
        self._embedding_cache = get_embedding_cache()

        self._load_or_create()
        logger.info(
            f"VectorStoreManager 初始化: persist_directory={self.persist_directory}, "
            f"hybrid_enabled={self.hybrid_enabled}"
        )

    def _load_or_create(self):
        """加载已有向量库或创建新的"""
        index_path = os.path.join(self.persist_directory, "index.faiss")
        if os.path.exists(index_path):
            try:
                self.vector_store = FAISS.load_local(
                    self.persist_directory,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                # 重建文档列表和 BM25 索引
                self._rebuild_bm25_index()
                logger.info(f"已加载向量库: {self.persist_directory}")
            except Exception as e:
                logger.error(f"加载向量库失败: {str(e)}")
                self.vector_store = None
        else:
            self.vector_store = None
            logger.info("向量库不存在，将在添加文档时创建")

    def _rebuild_bm25_index(self):
        """重建 BM25 索引"""
        if self.vector_store is None:
            return

        try:
            # 从 FAISS 获取所有文档
            docstore = self.vector_store.docstore
            index_to_id = self.vector_store.index_to_docstore_id
            self.documents = [docstore.search(index_to_id[i])
                             for i in range(len(index_to_id))]
            self._build_bm25()
            logger.debug(f"BM25 索引重建完成，文档数: {len(self.documents)}")
        except Exception as e:
            logger.warning(f"BM25 索引重建失败: {str(e)}")

    def _build_bm25(self):
        """构建 BM25 索引"""
        if not self.documents:
            self.bm25 = None
            return

        # 使用 jieba 分词
        tokenized_docs = [
            list(jieba.cut(doc.page_content)) for doc in self.documents
        ]
        self.bm25 = BM25Okapi(tokenized_docs)
        logger.debug("BM25 索引构建完成")

    def add_documents(self, documents: List[Document]):
        """添加文档到向量库"""
        if not documents:
            logger.warning("没有文档需要添加")
            return

        logger.info(f"添加 {len(documents)} 个文档到向量库")

        try:
            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(documents, self.embeddings)
            else:
                self.vector_store.add_documents(documents)

            # 更新文档列表和 BM25 索引
            self.documents.extend(documents)
            self._build_bm25()

            self._save()
            logger.info("文档添加成功")

        except Exception as e:
            logger.error(f"添加文档失败: {str(e)}")
            raise VectorStoreError(f"添加文档失败: {str(e)}")

    def _save(self):
        """持久化向量库"""
        if self.vector_store is not None:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.vector_store.save_local(self.persist_directory)
            logger.debug(f"向量库已保存: {self.persist_directory}")

    def search(
        self,
        query: str,
        k: int = None,
        score_threshold: float = None
    ) -> List[Document]:
        """
        检索文档，支持混合检索

        Args:
            query: 查询文本
            k: 返回结果数量
            score_threshold: 分数阈值

        Returns:
            匹配的文档列表
        """
        settings = get_settings()
        k = k or settings.top_k
        score_threshold = score_threshold or settings.score_threshold

        if self.vector_store is None:
            logger.warning("向量库为空")
            return []

        # 检查缓存
        search_type = "hybrid" if self.hybrid_enabled else "vector"
        cached = self._query_cache.get_cached_results(query, search_type)
        if cached is not None:
            logger.debug("使用缓存的检索结果")
            return cached[:k]

        logger.info(f"执行检索: query='{query[:50]}...', k={k}, type={search_type}")

        if self.hybrid_enabled and self.bm25 is not None:
            results = self._hybrid_search(query, k, score_threshold)
        else:
            results = self._vector_search(query, k, score_threshold)

        # 缓存结果
        self._query_cache.cache_results(query, results, search_type)

        return results

    def _vector_search(
        self,
        query: str,
        k: int,
        score_threshold: float
    ) -> List[Document]:
        """纯向量检索"""
        docs_with_scores = self.vector_store.similarity_search_with_score(query, k=k)
        filtered_docs = [
            doc for doc, score in docs_with_scores if score <= score_threshold
        ]
        logger.debug(f"向量检索返回 {len(filtered_docs)} 个结果")
        return filtered_docs

    def _bm25_search(self, query: str, k: int) -> List[Tuple[Document, float]]:
        """BM25 检索"""
        if self.bm25 is None or not self.documents:
            return []

        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)

        # 获取 top-k 结果
        doc_scores = list(zip(self.documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)

        return doc_scores[:k]

    def _hybrid_search(
        self,
        query: str,
        k: int,
        score_threshold: float
    ) -> List[Document]:
        """
        混合检索：结合向量检索和 BM25 检索

        使用 Reciprocal Rank Fusion (RRF) 算法融合结果
        """
        # 获取更多候选结果用于融合
        candidate_k = k * 3

        # 向量检索
        vector_results = self.vector_store.similarity_search_with_score(
            query, k=candidate_k
        )

        # BM25 检索
        bm25_results = self._bm25_search(query, candidate_k)

        # RRF 融合
        fused_results = self._reciprocal_rank_fusion(
            vector_results, bm25_results, k
        )

        logger.debug(f"混合检索返回 {len(fused_results)} 个结果")
        return fused_results

    def _reciprocal_rank_fusion(
        self,
        vector_results: List[Tuple[Document, float]],
        bm25_results: List[Tuple[Document, float]],
        k: int,
        rrf_k: int = 60
    ) -> List[Document]:
        """
        Reciprocal Rank Fusion 算法

        RRF score = sum(1 / (k + rank)) for each result list
        """
        doc_scores = {}

        # 处理向量检索结果
        for rank, (doc, _) in enumerate(vector_results):
            doc_id = doc.page_content[:100]  # 使用内容前100字符作为ID
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"doc": doc, "score": 0}
            doc_scores[doc_id]["score"] += self.vector_weight / (rrf_k + rank + 1)

        # 处理 BM25 结果
        for rank, (doc, _) in enumerate(bm25_results):
            doc_id = doc.page_content[:100]
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"doc": doc, "score": 0}
            doc_scores[doc_id]["score"] += self.bm25_weight / (rrf_k + rank + 1)

        # 按融合分数排序
        sorted_results = sorted(
            doc_scores.values(),
            key=lambda x: x["score"],
            reverse=True
        )

        return [item["doc"] for item in sorted_results[:k]]

    def is_empty(self) -> bool:
        """检查向量库是否为空"""
        return self.vector_store is None

    def get_stats(self) -> dict:
        """获取向量库统计信息"""
        return {
            "document_count": len(self.documents),
            "hybrid_enabled": self.hybrid_enabled,
            "cache_stats": self._query_cache.stats()
        }

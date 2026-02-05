"""FAISS 向量存储管理模块"""
import os
from typing import List, Optional
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings


class VectorStoreManager:
    """向量存储管理器，使用 FAISS 和 DashScope Embeddings"""

    def __init__(
        self,
        persist_directory: str = "vectorstore",
        embedding_model: str = "text-embedding-v2"
    ):
        self.persist_directory = persist_directory
        self.embeddings = DashScopeEmbeddings(model=embedding_model)
        self.vector_store: Optional[FAISS] = None
        self._load_or_create()

    def _load_or_create(self):
        """加载已有向量库或创建新的"""
        index_path = os.path.join(self.persist_directory, "index.faiss")
        if os.path.exists(index_path):
            self.vector_store = FAISS.load_local(
                self.persist_directory,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
        else:
            self.vector_store = None

    def add_documents(self, documents: List[Document]):
        """添加文档到向量库"""
        if not documents:
            return

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
        else:
            self.vector_store.add_documents(documents)

        self._save()

    def _save(self):
        """持久化向量库"""
        if self.vector_store is not None:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.vector_store.save_local(self.persist_directory)

    def search(self, query: str, k: int = 3, score_threshold: float = 0.5) -> List[Document]:
        """相似度检索，返回 top-k 结果"""
        if self.vector_store is None:
            return []

        docs_with_scores = self.vector_store.similarity_search_with_score(query, k=k)
        # 过滤低于阈值的结果（FAISS 返回的是距离，越小越相似）
        filtered_docs = [
            doc for doc, score in docs_with_scores if score <= score_threshold
        ]
        return filtered_docs if filtered_docs else []

    def is_empty(self) -> bool:
        """检查向量库是否为空"""
        return self.vector_store is None

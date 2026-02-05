"""文档加载与分块处理模块"""
import os
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class DocumentLoader:
    """文档加载器，支持 PDF 和 TXT 文件"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""]
        )

    def load_file(self, file_path: str) -> List[Document]:
        """加载单个文件并分块"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".txt":
            return self._load_txt(file_path)
        elif ext == ".pdf":
            return self._load_pdf(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

    def _load_txt(self, file_path: str) -> List[Document]:
        """加载 TXT 文件"""
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        docs = [Document(page_content=text, metadata={"source": file_path})]
        return self.text_splitter.split_documents(docs)

    def _load_pdf(self, file_path: str) -> List[Document]:
        """加载 PDF 文件"""
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"

        docs = [Document(page_content=text, metadata={"source": file_path})]
        return self.text_splitter.split_documents(docs)

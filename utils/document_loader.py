"""文档加载与分块处理模块"""
import os
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentLoaderError(Exception):
    """文档加载器异常基类"""
    pass


class FileNotFoundError(DocumentLoaderError):
    """文件不存在异常"""
    pass


class UnsupportedFormatError(DocumentLoaderError):
    """不支持的文件格式异常"""
    pass


class FileReadError(DocumentLoaderError):
    """文件读取异常"""
    pass


class DocumentLoader:
    """文档加载器，支持 PDF 和 TXT 文件"""

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""]
        )
        logger.info(
            f"DocumentLoader 初始化: chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap}"
        )

    def load_file(self, file_path: str) -> List[Document]:
        """加载单个文件并分块"""
        logger.info(f"开始加载文件: {file_path}")

        if not os.path.exists(file_path):
            logger.error(f"文件不存在: {file_path}")
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        logger.debug(f"文件扩展名: {ext}")

        try:
            if ext == ".txt":
                docs = self._load_txt(file_path)
            elif ext == ".pdf":
                docs = self._load_pdf(file_path)
            else:
                logger.error(f"不支持的文件格式: {ext}")
                raise UnsupportedFormatError(f"不支持的文件格式: {ext}")

            logger.info(f"文件加载成功: {file_path}, 生成 {len(docs)} 个文档块")
            return docs

        except (FileNotFoundError, UnsupportedFormatError):
            raise
        except UnicodeDecodeError as e:
            logger.error(f"文件编码错误: {file_path}, {str(e)}")
            raise FileReadError(f"文件编码错误，请确保文件为 UTF-8 编码: {str(e)}")
        except Exception as e:
            logger.error(f"文件读取失败: {file_path}, {str(e)}")
            raise FileReadError(f"文件读取失败: {str(e)}")

    def _load_txt(self, file_path: str) -> List[Document]:
        """加载 TXT 文件"""
        logger.debug(f"加载 TXT 文件: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        if not text.strip():
            logger.warning(f"文件内容为空: {file_path}")
            return []

        docs = [Document(page_content=text, metadata={"source": file_path})]
        return self.text_splitter.split_documents(docs)

    def _load_pdf(self, file_path: str) -> List[Document]:
        """加载 PDF 文件"""
        logger.debug(f"加载 PDF 文件: {file_path}")

        try:
            from pypdf import PdfReader
        except ImportError:
            logger.error("pypdf 未安装")
            raise FileReadError("PDF 支持需要安装 pypdf: pip install pypdf")

        try:
            reader = PdfReader(file_path)
            text = ""
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
                logger.debug(f"已处理第 {i + 1} 页")

            if not text.strip():
                logger.warning(f"PDF 文件内容为空: {file_path}")
                return []

            docs = [Document(page_content=text, metadata={"source": file_path})]
            return self.text_splitter.split_documents(docs)

        except Exception as e:
            logger.error(f"PDF 解析失败: {file_path}, {str(e)}")
            raise FileReadError(f"PDF 解析失败: {str(e)}")

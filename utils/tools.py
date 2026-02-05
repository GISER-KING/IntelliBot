"""Agent 工具定义模块"""
from typing import List
from langchain_core.tools import tool
import numexpr


def create_tools(vector_store_manager) -> List:
    """创建所有 Agent 工具"""

    @tool
    def faq_search(query: str) -> str:
        """搜索产品FAQ知识库，用于回答产品相关问题。输入应该是用户的问题或关键词。"""
        if vector_store_manager.is_empty():
            return "知识库为空，请先上传文档。"

        docs = vector_store_manager.search(query, k=3, score_threshold=1.0)

        if not docs:
            return "未找到相关内容。"

        results = []
        for i, doc in enumerate(docs, 1):
            results.append(f"[{i}] {doc.page_content}")

        return "\n\n".join(results)

    @tool
    def calculator(expression: str) -> str:
        """进行数学计算，如加减乘除、百分比等。输入应该是数学表达式，如 '200 * 1.15' 或 '100 + 50'。"""
        try:
            expression = expression.strip()
            result = numexpr.evaluate(expression).item()
            return f"计算结果: {result}"
        except Exception as e:
            return f"计算错误: {str(e)}。请确保输入有效的数学表达式。"

    return [faq_search, calculator]

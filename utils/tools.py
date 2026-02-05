"""Agent 工具定义模块 - 包含安全验证"""
import re
from typing import List

import numexpr
from langchain_core.tools import tool

from config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)

# 安全的数学表达式模式：只允许数字、运算符、括号、空格
SAFE_EXPRESSION_PATTERN = re.compile(r'^[\d\s\+\-\*\/\.\(\)%]+$')


def validate_expression(expression: str) -> tuple[bool, str]:
    """
    验证数学表达式的安全性

    Args:
        expression: 待验证的表达式

    Returns:
        (是否安全, 错误消息)
    """
    settings = get_settings()

    # 检查长度
    if len(expression) > settings.max_expression_length:
        return False, f"表达式过长，最大允许 {settings.max_expression_length} 个字符"

    # 检查字符
    if not SAFE_EXPRESSION_PATTERN.match(expression):
        return False, "表达式包含不允许的字符，只能使用数字和基本运算符(+-*/%.)"

    # 检查括号匹配
    if expression.count('(') != expression.count(')'):
        return False, "括号不匹配"

    return True, ""


def create_tools(vector_store_manager) -> List:
    """创建所有 Agent 工具"""
    settings = get_settings()

    @tool
    def faq_search(query: str) -> str:
        """搜索产品FAQ知识库，用于回答产品相关问题。输入应该是用户的问题或关键词。"""
        logger.info(f"FAQ 搜索: {query[:50]}...")

        # 输入验证
        if not query or not query.strip():
            return "请提供有效的搜索关键词。"

        if len(query) > settings.max_query_length:
            return f"查询过长，请限制在 {settings.max_query_length} 个字符以内。"

        if vector_store_manager.is_empty():
            logger.warning("知识库为空")
            return "知识库为空，请先上传文档。"

        docs = vector_store_manager.search(query, k=settings.top_k)

        if not docs:
            logger.info("未找到相关内容")
            return "未找到相关内容。"

        results = []
        for i, doc in enumerate(docs, 1):
            results.append(f"[{i}] {doc.page_content}")

        logger.info(f"找到 {len(docs)} 个相关结果")
        return "\n\n".join(results)

    @tool
    def calculator(expression: str) -> str:
        """
        进行数学计算，如加减乘除、百分比等。
        输入应该是数学表达式，如 '200 * 1.15' 或 '100 + 50'。
        只支持基本运算符: + - * / % ( )
        """
        logger.info(f"计算器调用: {expression}")

        expression = expression.strip()

        # 安全验证
        is_safe, error_msg = validate_expression(expression)
        if not is_safe:
            logger.warning(f"表达式验证失败: {error_msg}")
            return f"错误：{error_msg}"

        try:
            result = numexpr.evaluate(expression).item()
            logger.info(f"计算结果: {result}")
            return f"计算结果: {result}"
        except ZeroDivisionError:
            logger.warning("除零错误")
            return "错误：除数不能为零"
        except Exception as e:
            logger.error(f"计算错误: {str(e)}")
            return f"计算错误: {str(e)}。请确保输入有效的数学表达式。"

    return [faq_search, calculator]

"""Tools 单元测试"""
import pytest
from unittest.mock import MagicMock, patch


class TestCalculator:
    """Calculator 工具测试"""

    def test_validate_safe_expression(self, mock_settings):
        """测试安全表达式验证"""
        from utils.tools import validate_expression

        # 安全表达式
        assert validate_expression("1 + 2")[0] is True
        assert validate_expression("100 * 0.15")[0] is True
        assert validate_expression("(10 + 20) * 3")[0] is True
        assert validate_expression("100 / 5")[0] is True
        assert validate_expression("50 % 3")[0] is True

    def test_validate_unsafe_expression(self, mock_settings):
        """测试不安全表达式验证"""
        from utils.tools import validate_expression

        # 不安全表达式
        assert validate_expression("import os")[0] is False
        assert validate_expression("__import__('os')")[0] is False
        assert validate_expression("eval('1+1')")[0] is False
        assert validate_expression("exec('print(1)')")[0] is False
        assert validate_expression("open('/etc/passwd')")[0] is False

    def test_validate_expression_length(self, mock_settings):
        """测试表达式长度限制"""
        from utils.tools import validate_expression

        # 超长表达式
        long_expr = "1+" * 100 + "1"
        is_safe, msg = validate_expression(long_expr)
        assert is_safe is False
        assert "过长" in msg

    def test_validate_unmatched_parentheses(self, mock_settings):
        """测试括号不匹配"""
        from utils.tools import validate_expression

        assert validate_expression("(1 + 2")[0] is False
        assert validate_expression("1 + 2)")[0] is False
        assert validate_expression("((1 + 2)")[0] is False

    def test_calculator_basic_operations(self, mock_settings):
        """测试基本计算操作"""
        from utils.tools import create_tools

        mock_vector_store = MagicMock()
        tools = create_tools(mock_vector_store)

        calculator = next(t for t in tools if t.name == "calculator")

        assert "100" in calculator.invoke("50 + 50")
        assert "50" in calculator.invoke("100 - 50")
        assert "200" in calculator.invoke("100 * 2")
        assert "25" in calculator.invoke("100 / 4")

    def test_calculator_unsafe_input(self, mock_settings):
        """测试计算器拒绝不安全输入"""
        from utils.tools import create_tools

        mock_vector_store = MagicMock()
        tools = create_tools(mock_vector_store)

        calculator = next(t for t in tools if t.name == "calculator")

        result = calculator.invoke("import os")
        assert "错误" in result


class TestFaqSearch:
    """FAQ 搜索工具测试"""

    def test_faq_search_empty_store(self, mock_settings):
        """测试空知识库搜索"""
        from utils.tools import create_tools

        mock_vector_store = MagicMock()
        mock_vector_store.is_empty.return_value = True

        tools = create_tools(mock_vector_store)
        faq_search = next(t for t in tools if t.name == "faq_search")

        result = faq_search.invoke("测试查询")
        assert "知识库为空" in result

    def test_faq_search_empty_query(self, mock_settings):
        """测试空查询"""
        from utils.tools import create_tools

        mock_vector_store = MagicMock()
        tools = create_tools(mock_vector_store)
        faq_search = next(t for t in tools if t.name == "faq_search")

        result = faq_search.invoke("")
        assert "请提供有效的搜索关键词" in result

    def test_faq_search_query_too_long(self, mock_settings):
        """测试查询过长"""
        mock_settings.max_query_length = 100

        from utils.tools import create_tools

        mock_vector_store = MagicMock()
        mock_vector_store.is_empty.return_value = False

        tools = create_tools(mock_vector_store)
        faq_search = next(t for t in tools if t.name == "faq_search")

        long_query = "测试" * 100
        result = faq_search.invoke(long_query)
        assert "查询过长" in result

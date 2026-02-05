"""Agent 构建与配置模块"""
from typing import Callable, List

from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent

from config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


def create_faq_agent(tools: List[Callable], model_name: str = None):
    """创建 FAQ Agent"""
    settings = get_settings()
    model_name = model_name or settings.model_name

    logger.info(f"创建 FAQ Agent: model={model_name}, temperature={settings.temperature}")

    # 初始化 ChatModel
    llm = ChatTongyi(
        model_name=model_name,
        temperature=settings.temperature
    )

    # 系统提示词
    system_prompt = """你是一个智能问答助手，可以帮助用户解答产品相关问题和进行数学计算。

回答策略：
1. 当用户询问产品相关问题时，优先使用 faq_search 工具检索知识库
2. 如果检索结果为空或不相关，明确告知用户"未找到相关内容"
3. 如果问题涉及数学计算（如价格计算、折扣计算等），使用 calculator 工具
4. 保持对话连贯性，理解上下文
5. 用中文回答所有问题"""

    # 创建 Agent - 使用 prompt 参数传递系统消息
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=SystemMessage(content=system_prompt),
    )

    logger.info("FAQ Agent 创建成功")
    return agent

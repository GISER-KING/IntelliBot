"""Agent 构建与配置模块"""
from typing import List, Callable
from langchain.agents import create_agent
from langchain_community.chat_models import ChatTongyi


def create_faq_agent(tools: List[Callable], model_name: str = "qwen-plus"):
    """创建 FAQ Agent"""
    # 初始化 ChatModel
    llm = ChatTongyi(model_name=model_name, temperature=0.1)

    # 系统提示词
    system_prompt = """你是一个智能问答助手，可以帮助用户解答产品相关问题和进行数学计算。

回答策略：
1. 当用户询问产品相关问题时，优先使用 faq_search 工具检索知识库
2. 如果检索结果为空或不相关，明确告知用户"未找到相关内容"
3. 如果问题涉及数学计算（如价格计算、折扣计算等），使用 calculator 工具
4. 保持对话连贯性，理解上下文
5. 用中文回答所有问题"""

    # 创建 Agent
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    return agent

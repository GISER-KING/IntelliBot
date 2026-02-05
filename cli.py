"""命令行交互入口"""
import os

from dotenv import load_dotenv

from config import get_settings
from utils.document_loader import DocumentLoader, DocumentLoaderError
from utils.vector_store import VectorStoreManager, VectorStoreError
from utils.tools import create_tools
from utils.agent import create_faq_agent
from utils.logger import get_logger
from utils.monitoring import setup_langsmith, health_check, track_latency


def main():
    # 加载环境变量
    load_dotenv()

    # 初始化日志
    logger = get_logger(__name__)

    # 配置 LangSmith
    setup_langsmith()

    # 获取配置
    settings = get_settings()

    print("=" * 50)
    print("智能FAQ问答助手 - 命令行版")
    print("=" * 50)

    # 初始化组件
    print("正在初始化...")
    logger.info("CLI 启动")

    try:
        vector_store = VectorStoreManager()
        document_loader = DocumentLoader()
    except Exception as e:
        print(f"初始化失败: {str(e)}")
        logger.error(f"初始化失败: {str(e)}")
        return

    # 加载示例FAQ
    sample_path = "data/sample_faq.txt"
    if os.path.exists(sample_path) and vector_store.is_empty():
        print("正在加载示例FAQ文档...")
        try:
            docs = document_loader.load_file(sample_path)
            vector_store.add_documents(docs)
            print(f"已加载 {len(docs)} 个文档块")
            logger.info(f"示例FAQ已加载: {len(docs)} 个文档块")
        except (DocumentLoaderError, VectorStoreError) as e:
            print(f"加载示例FAQ失败: {str(e)}")
            logger.error(f"加载示例FAQ失败: {str(e)}")

    # 创建 Agent
    tools = create_tools(vector_store)
    agent = create_faq_agent(tools)

    print("\n初始化完成！输入问题开始对话，输入 'exit' 或 'quit' 退出。")
    print("输入 'status' 查看系统状态。")
    print("-" * 50)

    # 消息历史
    messages = []

    # 交互循环
    while True:
        try:
            user_input = input("\n您: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit", "q"]:
                print("再见！")
                logger.info("CLI 退出")
                break

            if user_input.lower() == "status":
                health = health_check()
                print("\n系统状态:")
                for key, value in health.items():
                    if isinstance(value, dict):
                        print(f"  {key}:")
                        for k, v in value.items():
                            print(f"    {k}: {v}")
                    else:
                        print(f"  {key}: {value}")
                continue

            logger.info(f"用户输入: {user_input[:50]}...")

            # 添加用户消息
            messages.append({"role": "user", "content": user_input})

            # 获取回复
            with track_latency("Agent 调用"):
                result = agent.invoke({"messages": messages})
                answer = result["messages"][-1].content
                messages = result["messages"]

            print(f"\n助手: {answer}")
            logger.info(f"Agent 回复: {answer[:50]}...")

        except KeyboardInterrupt:
            print("\n\n再见！")
            logger.info("CLI 被中断")
            break
        except Exception as e:
            print(f"\n发生错误: {str(e)}")
            logger.error(f"CLI 错误: {str(e)}")


if __name__ == "__main__":
    main()

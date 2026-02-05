"""命令行交互入口"""
import os
from dotenv import load_dotenv

from utils.document_loader import DocumentLoader
from utils.vector_store import VectorStoreManager
from utils.tools import create_tools
from utils.agent import create_faq_agent


def main():
    # 加载环境变量
    load_dotenv()

    print("=" * 50)
    print("智能FAQ问答助手 - 命令行版")
    print("=" * 50)

    # 初始化组件
    print("正在初始化...")
    vector_store = VectorStoreManager(persist_directory="vectorstore")
    document_loader = DocumentLoader()

    # 加载示例FAQ
    sample_path = "data/sample_faq.txt"
    if os.path.exists(sample_path) and vector_store.is_empty():
        print("正在加载示例FAQ文档...")
        docs = document_loader.load_file(sample_path)
        vector_store.add_documents(docs)
        print(f"已加载 {len(docs)} 个文档块")

    # 创建 Agent
    tools = create_tools(vector_store)
    agent = create_faq_agent(tools)

    print("\n初始化完成！输入问题开始对话，输入 'exit' 或 'quit' 退出。")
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
                break

            # 添加用户消息
            messages.append({"role": "user", "content": user_input})

            # 获取回复
            result = agent.invoke({"messages": messages})
            answer = result["messages"][-1].content
            messages = result["messages"]

            print(f"\n助手: {answer}")

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n发生错误: {str(e)}")


if __name__ == "__main__":
    main()

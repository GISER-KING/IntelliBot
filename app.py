"""Streamlit 主应用入口"""
import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from utils.document_loader import DocumentLoader
from utils.vector_store import VectorStoreManager
from utils.tools import create_tools
from utils.agent import create_faq_agent

# 加载环境变量
load_dotenv()

# 页面配置
st.set_page_config(
    page_title="智能FAQ问答助手",
    page_icon="🤖",
    layout="wide"
)

# 初始化 session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStoreManager(persist_directory="vectorstore")

if "document_loader" not in st.session_state:
    st.session_state.document_loader = DocumentLoader()

if "agent" not in st.session_state:
    tools = create_tools(st.session_state.vector_store)
    st.session_state.agent = create_faq_agent(tools)


def load_sample_faq():
    """加载示例FAQ文档"""
    sample_path = "data/sample_faq.txt"
    if os.path.exists(sample_path):
        docs = st.session_state.document_loader.load_file(sample_path)
        st.session_state.vector_store.add_documents(docs)
        return True
    return False


# 侧边栏
with st.sidebar:
    st.header("📁 文档管理")

    # 文档上传
    uploaded_file = st.file_uploader(
        "上传FAQ文档",
        type=["txt", "pdf"],
        help="支持 TXT 和 PDF 格式"
    )

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            docs = st.session_state.document_loader.load_file(tmp_path)
            st.session_state.vector_store.add_documents(docs)
            st.success(f"成功加载 {len(docs)} 个文档块")
        except Exception as e:
            st.error(f"加载失败: {str(e)}")
        finally:
            os.unlink(tmp_path)

    st.divider()

    # 加载示例文档
    if st.button("📚 加载示例FAQ", use_container_width=True):
        if load_sample_faq():
            st.success("示例FAQ已加载")
        else:
            st.error("示例文件不存在")

    st.divider()

    # 清空对话
    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_messages = []
        tools = create_tools(st.session_state.vector_store)
        st.session_state.agent = create_faq_agent(tools)
        st.rerun()

    st.divider()
    st.caption("💡 提示：先上传FAQ文档或加载示例，然后开始提问")

# 主界面
st.title("🤖 智能FAQ问答助手")
st.caption("基于 LangChain + 通义千问 的智能问答系统")

# 显示对话历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("请输入您的问题..."):
    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 获取 Agent 回复
    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            try:
                # 添加用户消息到 agent 消息历史
                st.session_state.agent_messages.append({
                    "role": "user",
                    "content": prompt
                })
                # 调用 agent
                result = st.session_state.agent.invoke(
                    {"messages": st.session_state.agent_messages}
                )
                # 获取最后一条 AI 消息
                answer = result["messages"][-1].content
                # 更新 agent 消息历史
                st.session_state.agent_messages = result["messages"]
            except Exception as e:
                answer = f"发生错误: {str(e)}"

        st.markdown(answer)

    # 添加助手消息
    st.session_state.messages.append({"role": "assistant", "content": answer})

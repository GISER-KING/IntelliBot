# 智能FAQ问答助手

基于 LangChain 1.x + 阿里云通义千问的智能问答 Agent 系统。

## 功能特性

- **FAQ 知识库检索**：基于向量相似度搜索，快速找到相关答案
- **数学计算**：支持价格计算、折扣计算等数学运算
- **对话记忆**：保持上下文连贯性，理解多轮对话
- **动态文档上传**：支持实时上传新的 FAQ 文档
- **双入口**：提供 Web 界面和命令行两种交互方式

## 技术架构

| 组件 | 技术选型 |
|------|----------|
| LLM | 通义千问 ChatTongyi (qwen-plus) |
| Embeddings | DashScope text-embedding-v2 |
| 向量存储 | FAISS |
| Agent 框架 | LangChain 1.x create_agent (基于 LangGraph) |
| Web 界面 | Streamlit |

## 环境要求

- Python 3.9+
- LangChain 1.x (已测试 1.2.8)

## 安装步骤

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖：
- `langchain>=1.0.0` - LangChain 核心框架
- `langchain-community>=0.4.0` - 社区集成（包含 ChatTongyi、DashScopeEmbeddings）
- `langgraph>=0.2.0` - Agent 图执行引擎
- `faiss-cpu>=1.7.4` - 向量存储
- `streamlit>=1.30.0` - Web 界面

### 2. 配置环境变量

复制环境变量模板并填写 API Key：

```bash
# Linux/Mac
cp .env.example .env

# Windows
copy .env.example .env
```

编辑 `.env` 文件，填入阿里云 DashScope API Key：

```
DASHSCOPE_API_KEY=your_api_key_here
```

> 获取 API Key：访问 [阿里云 DashScope 控制台](https://dashscope.console.aliyun.com/)

## 运行方式

### Web 界面（推荐）

```bash
streamlit run app.py
```

浏览器访问 http://localhost:8501

### 命令行

```bash
python cli.py
```

## 使用说明

1. **加载文档**：首次使用时，点击侧边栏"加载示例FAQ"或上传自己的文档
2. **开始提问**：在输入框中输入问题
3. **计算功能**：可以询问涉及数学计算的问题

### 示例问题

- "智能助手Pro有什么功能？"
- "价格是多少？"
- "如果原价200元，涨价15%是多少？"
- "有什么优惠活动？"
- "明天天气如何？" → 应返回"未找到相关内容"

## 项目结构

```
├── app.py                 # Streamlit Web 应用
├── cli.py                 # 命令行入口
├── requirements.txt       # Python 依赖
├── .env.example           # 环境变量模板
├── README.md              # 说明文档
├── data/
│   └── sample_faq.txt     # 示例FAQ文档
├── utils/
│   ├── __init__.py        # 包初始化
│   ├── document_loader.py # 文档加载与分块
│   ├── vector_store.py    # FAISS 向量存储管理
│   ├── tools.py           # Agent 工具定义
│   └── agent.py           # Agent 构建配置
└── vectorstore/           # FAISS 索引持久化目录
```

## 设计说明

### Agent 工具

使用 `@tool` 装饰器定义工具函数：

1. **faq_search**：检索知识库，用于回答产品相关问题
2. **calculator**：数学计算，用于价格、折扣等计算

### 回答策略

1. 优先使用 faq_search 检索知识库
2. 检索无结果时明确告知用户"未找到相关内容"
3. 涉及计算时使用 calculator 工具
4. 通过消息历史保持对话连贯性

### LangChain 1.x API 说明

本项目使用 LangChain 1.x 的新 API：

```python
from langchain.agents import create_agent
from langchain_community.chat_models import ChatTongyi
from langchain_core.tools import tool

agent = create_agent(
    model=ChatTongyi(model_name="qwen-plus"),
    tools=[faq_search, calculator],
    system_prompt="..."
)

result = agent.invoke({"messages": messages})
```

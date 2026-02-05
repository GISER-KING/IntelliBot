# 智能FAQ问答助手

基于 LangChain + 阿里云通义千问的智能问答 Agent 系统。

## 功能特性

- **FAQ 知识库检索**：基于向量相似度搜索，快速找到相关答案
- **混合检索**：结合向量检索和 BM25 检索，提高检索准确性
- **数学计算**：支持价格计算、折扣计算等数学运算（带安全验证）
- **对话记忆**：保持上下文连贯性，理解多轮对话
- **动态文档上传**：支持实时上传新的 FAQ 文档
- **双入口**：提供 Web 界面和命令行两种交互方式
- **缓存机制**：查询结果缓存，提升响应速度
- **监控集成**：支持 LangSmith 追踪和性能监控
- **Docker 支持**：一键部署

## 技术架构

| 组件 | 技术选型 |
|------|----------|
| LLM | 通义千问 ChatTongyi (qwen-plus) |
| Embeddings | DashScope text-embedding-v2 |
| 向量存储 | FAISS |
| 检索增强 | BM25 + 向量混合检索 (RRF) |
| Agent 框架 | LangGraph create_react_agent |
| Web 界面 | Streamlit |
| 配置管理 | pydantic-settings |
| 监控 | LangSmith |

### 系统架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                         用户界面层                               │
│  ┌─────────────────┐              ┌─────────────────┐           │
│  │   Streamlit     │              │      CLI        │           │
│  │   (app.py)      │              │    (cli.py)     │           │
│  └────────┬────────┘              └────────┬────────┘           │
└───────────┼────────────────────────────────┼────────────────────┘
            │                                │
            └────────────┬───────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                        Agent 层                                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │              LangGraph ReAct Agent                       │    │
│  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐  │    │
│  │  │ faq_search  │    │ calculator  │    │   更多工具   │  │    │
│  │  └─────────────┘    └─────────────┘    └─────────────┘  │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                       检索层                                     │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │              VectorStoreManager                          │    │
│  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐  │    │
│  │  │ FAISS 向量  │    │  BM25 索引  │    │  RRF 融合   │  │    │
│  │  └─────────────┘    └─────────────┘    └─────────────┘  │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                      基础设施层                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐        │
│  │  配置    │  │   日志   │  │   缓存   │  │   监控   │        │
│  │ config   │  │  logger  │  │  cache   │  │monitoring│        │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘        │
└─────────────────────────────────────────────────────────────────┘
```

### 混合检索流程

```
用户查询
    │
    ▼
┌───────────────────┐
│   查询缓存检查     │ ──命中──▶ 返回缓存结果
└─────────┬─────────┘
          │ 未命中
          ▼
    ┌─────┴─────┐
    │           │
    ▼           ▼
┌───────┐  ┌───────┐
│ FAISS │  │ BM25  │
│向量检索│  │关键词 │
└───┬───┘  └───┬───┘
    │          │
    └────┬─────┘
         ▼
┌─────────────────┐
│  RRF 分数融合   │
│ (Reciprocal    │
│  Rank Fusion)  │
└────────┬────────┘
         ▼
┌─────────────────┐
│   结果缓存      │
└────────┬────────┘
         ▼
    返回结果
```

## 环境要求

- Python 3.9+
- Docker (可选)

## 快速开始

### 1. 克隆项目

```bash
git clone <repository-url>
cd faq-agent
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
# Linux/Mac
cp .env.example .env

# Windows
copy .env.example .env
```

编辑 `.env` 文件：

```bash
# 必填
DASHSCOPE_API_KEY=your_api_key_here
```

> 获取 API Key：访问 [阿里云 DashScope 控制台](https://dashscope.console.aliyun.com/)

### 4. 运行应用

```bash
# Web 界面
streamlit run app.py

# 命令行
python cli.py
```

## Docker 部署

```bash
# 构建并启动
docker-compose up --build

# 后台运行
docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止服务
docker-compose down

# CLI 模式
docker-compose --profile cli run faq-agent-cli
```

## 使用说明

### Web 界面

1. **加载文档**：点击侧边栏"加载示例FAQ"或上传自己的文档
2. **开始提问**：在输入框中输入问题
3. **查看状态**：展开侧边栏"系统状态"查看运行信息

### 命令行

```bash
$ python cli.py
==================================================
智能FAQ问答助手 - 命令行版
==================================================
正在初始化...
正在加载示例FAQ文档...
已加载 5 个文档块

初始化完成！输入问题开始对话，输入 'exit' 或 'quit' 退出。
输入 'status' 查看系统状态。
--------------------------------------------------

您: 产品价格是多少？

助手: 根据FAQ信息，智能助手Pro的价格为199元/月...
```

### 示例问题

| 问题类型 | 示例 | 预期行为 |
|---------|------|---------|
| FAQ 查询 | "智能助手Pro有什么功能？" | 检索知识库返回答案 |
| 价格查询 | "价格是多少？" | 检索知识库返回价格信息 |
| 数学计算 | "200元涨价15%是多少？" | 使用 calculator 工具计算 |
| 混合问题 | "会员价打9折后是多少？" | 先检索价格，再计算折扣 |
| 无关问题 | "明天天气如何？" | 返回"未找到相关内容" |

## 项目结构

```
├── app.py                 # Streamlit Web 应用
├── cli.py                 # 命令行入口
├── config.py              # 配置管理 (pydantic-settings)
├── requirements.txt       # Python 依赖
├── .env.example           # 环境变量模板
├── Dockerfile             # Docker 多阶段构建
├── docker-compose.yml     # Docker Compose 配置
├── README.md              # 说明文档
├── data/
│   └── sample_faq.txt     # 示例FAQ文档
├── utils/
│   ├── __init__.py        # 包初始化与导出
│   ├── document_loader.py # 文档加载与分块
│   ├── vector_store.py    # FAISS 向量存储 + BM25 混合检索
│   ├── tools.py           # Agent 工具定义 (带安全验证)
│   ├── agent.py           # Agent 构建配置
│   ├── logger.py          # 统一日志模块
│   ├── cache.py           # LRU 缓存实现
│   └── monitoring.py      # 性能监控与 LangSmith 集成
├── tests/                 # 测试目录
│   ├── __init__.py
│   ├── conftest.py        # pytest fixtures
│   ├── test_document_loader.py
│   ├── test_vector_store.py
│   ├── test_tools.py
│   └── test_integration.py
├── logs/                  # 日志目录 (自动创建)
└── vectorstore/           # FAISS 索引持久化目录
```

## 配置说明

所有配置项都可以通过环境变量覆盖，详见 `.env.example`。

### 核心配置

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| DASHSCOPE_API_KEY | (必填) | 阿里云 DashScope API Key |
| MODEL_NAME | qwen-plus | LLM 模型名称 |
| EMBEDDING_MODEL | text-embedding-v2 | Embedding 模型 |
| TEMPERATURE | 0.1 | 模型温度参数 |

### 检索配置

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| HYBRID_SEARCH_ENABLED | true | 是否启用混合检索 |
| BM25_WEIGHT | 0.3 | BM25 检索权重 |
| VECTOR_WEIGHT | 0.7 | 向量检索权重 |
| TOP_K | 3 | 返回结果数量 |

### 缓存配置

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| CACHE_ENABLED | true | 是否启用缓存 |
| CACHE_TTL | 3600 | 缓存过期时间(秒) |
| CACHE_MAX_SIZE | 1000 | 最大缓存条目数 |

### 监控配置

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| LANGSMITH_ENABLED | false | 是否启用 LangSmith |
| LANGSMITH_API_KEY | - | LangSmith API Key |
| LANGSMITH_PROJECT | faq-agent | LangSmith 项目名 |
| LOG_LEVEL | INFO | 日志级别 |

## 测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行特定测试文件
pytest tests/test_tools.py -v

# 生成覆盖率报告
pytest tests/ -v --cov=utils --cov-report=html

# 查看覆盖率报告
open htmlcov/index.html  # Mac
start htmlcov/index.html # Windows
```

## 安全特性

### Calculator 安全验证

```python
# 允许的表达式
"100 + 50"      # ✓ 基本运算
"200 * 1.15"    # ✓ 小数运算
"(100 + 50) * 2" # ✓ 括号运算

# 拒绝的表达式
"import os"           # ✗ 代码注入
"__import__('os')"    # ✗ 动态导入
"eval('1+1')"         # ✗ eval 调用
"open('/etc/passwd')" # ✗ 文件操作
```

### 输入验证

- 表达式长度限制：100 字符
- 查询长度限制：1000 字符
- 只允许数字和基本运算符：`0-9 + - * / . ( ) %`

## 监控与追踪

### 启用 LangSmith

```bash
# .env 文件
LANGSMITH_ENABLED=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=faq-agent
```

访问 [LangSmith](https://smith.langchain.com/) 查看：
- Agent 调用链路
- 工具调用详情
- 延迟和错误统计

### 健康检查

```python
from utils.monitoring import health_check

status = health_check()
# {
#     "status": "healthy",
#     "version": "1.0.0",
#     "config": {...},
#     "metrics": {
#         "total_requests": 100,
#         "average_latency_ms": 150.5,
#         "cache_hit_rate": "75.00%"
#     }
# }
```

## 常见问题

### Q: 如何添加新的 FAQ 文档？

**Web 界面**：点击侧边栏的文件上传按钮，支持 TXT 和 PDF 格式。

**编程方式**：
```python
from utils import DocumentLoader, VectorStoreManager

loader = DocumentLoader()
vector_store = VectorStoreManager()

docs = loader.load_file("path/to/your/faq.txt")
vector_store.add_documents(docs)
```

### Q: 如何调整检索效果？

1. **调整混合检索权重**：修改 `BM25_WEIGHT` 和 `VECTOR_WEIGHT`
2. **调整返回数量**：修改 `TOP_K`
3. **禁用混合检索**：设置 `HYBRID_SEARCH_ENABLED=false`

### Q: 缓存不生效？

检查配置：
```bash
CACHE_ENABLED=true
CACHE_TTL=3600  # 确保 TTL 足够长
```

### Q: 如何查看详细日志？

```bash
LOG_LEVEL=DEBUG
LOG_FILE=logs/app.log
```

## 扩展开发

### 添加新工具

```python
# utils/tools.py
@tool
def new_tool(param: str) -> str:
    """工具描述，Agent 会根据此描述决定何时使用"""
    # 实现逻辑
    return result

def create_tools(vector_store_manager) -> List:
    # ... 现有工具
    return [faq_search, calculator, new_tool]
```

### 自定义检索策略

```python
# utils/vector_store.py
class VectorStoreManager:
    def custom_search(self, query: str) -> List[Document]:
        # 实现自定义检索逻辑
        pass
```

## 依赖说明

主要依赖：
- `langchain>=0.3.0` - LangChain 核心框架
- `langgraph>=0.2.0` - Agent 图执行引擎
- `langchain-community>=0.3.0` - 社区集成
- `faiss-cpu>=1.7.4` - 向量存储
- `rank-bm25>=0.2.2` - BM25 检索
- `pydantic-settings>=2.0.0` - 配置管理
- `streamlit>=1.30.0` - Web 界面

## License

MIT License

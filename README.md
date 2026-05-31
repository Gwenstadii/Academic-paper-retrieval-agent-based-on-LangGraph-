# Agent 学习项目

基于 LangChain + LangGraph + DeepSeek 的 AI Agent 学习项目。三个 Demo 体现一条学习路径：**纯对话 → 工具调用 → 多节点状态机**，终点是一个功能完整的科学论文 AI 研究助手。

## 学习路线

```
simple_demo/          MCP/                 paper_agent/
(基础会话代理)  ──→  (MCP 工具代理)  ──→  (科学论文研究助手)

纯 LLM 对话           大模型学会调工具        5 节点 StateGraph
无外部工具             MCP 协议通信            条件路由 + 自检
历史记录管理           服务端/客户端分离        插件化工具系统
                                                  Web 界面
```

## 三个 Demo

### 1. simple_demo/ — 基础会话代理

**学什么：** LangChain 的 ChatOpenAI、Prompt 模板、对话历史管理。

核心调用链：`用户输入 → Prompt(系统+历史+输入) → DeepSeek → 自动写回历史`

- `ChatOpenAI(base_url="https://api.deepseek.com")` — 用 OpenAI 兼容协议对接国产模型
- `RunnableWithMessageHistory` — 自动维护多轮对话上下文
- `InMemoryChatMessageHistory` — 按 session_id 隔离的多会话存储

### 2. MCP/ — MCP 工具代理

**学什么：** MCP 协议、工具暴露与发现、ReAct Agent。

- **math_server.py** — FastMCP 服务端，暴露 3 个工具（查学生/加学生/排名），封装模拟数据库的增删改查，统一返回 `{status, message, data}`
- **mcp.py** — 通过 stdio 子进程连接服务端，`load_mcp_tools()` 自动发现工具，`create_tool_calling_agent` + `AgentExecutor` 构建 ReAct Agent

### 3. paper_agent/ — 科学论文研究助手（旗舰项目）

**学什么：** LangGraph StateGraph、结构化输出、条件路由、自检循环、插件系统、SSE 流式输出、FastAPI Web 服务。

详细说明见 [paper_agent/README.md](paper_agent/README.md)，核心技术解析见 [paper_agent/code.md](paper_agent/code.md)。

## paper_agent 功能总览

### 工具系统（6 个可拔插插件）

| 工具 | 来源 | 费用 | 说明 |
|---|---|---|---|
| `semantic-scholar` | Semantic Scholar API | 免费免 Key | 2 亿+ 论文，首选搜索引擎 |
| `arxiv-search` | arXiv API | 免费免 Key | 200 万+ 预印本，前沿研究 |
| `search-papers` | CORE API | 免费需 Key | 1.36 亿论文，支持复杂查询 |
| `download-paper` | PDF 直链 | — | 下载 PDF + 提取文本 + 本地保存 |
| `translate-text` | DeepSeek | 复用现有 Key | 学术文本中英互译 |
| `ask-human-feedback` | — | — | 执行中途向用户提问 |

### 工作流（5 节点 StateGraph）

```
用户输入 → ①决策(闲聊?) → ②规划(分步计划) → ③代理⇄④工具(执行检索)
                                              ↓
                                          ⑤评判(自检质量)
                                          ↓
                                   通过→输出 / 不通过→重新规划
```

### 技术架构

| 层 | 技术 | 说明 |
|---|---|---|
| **大模型** | DeepSeek Chat | OpenAI 兼容协议，国内可用，¥1/M tokens |
| **工作流引擎** | LangGraph StateGraph | 5 节点 + 3 条件路由 + 自检循环 |
| **路由决策** | `with_structured_output` + Pydantic | LLM 输出 bool 决定分支，消除文本解析的不确定性 |
| **工具系统** | 可拔插插件 | `plugins/*.py` 放文件即生效，无需改任何代码 |
| **Web 服务** | FastAPI + SSE | 流式输出，前端实时看到每个节点的处理过程 |
| **前端** | 单页 HTML | 学术配色、论文卡片、下载进度条、艺术感落地页 |
| **论文来源** | 3 个 API | Semantic Scholar + arXiv + CORE，总计 3.3 亿+ 论文 |

### 运行方式

```bash
# 命令行版
python -m paper_agent.main

# Web 版（本机访问）
python paper_agent/server.py
# 浏览器打开 http://127.0.0.1:8000

# Web 版（局域网共享）
HOST=0.0.0.0 python paper_agent/server.py
```

### 添加新搜索源（3 步，< 2 分钟）

```python
# 1. 在 paper_agent/plugins/ 下创建 my_source.py
@tool("my-source")
def my_search(query: str, max_results: int = 5) -> str:
    """Search papers from MySource API..."""
    ...

def get_tools():
    return [my_search]

# 2. 重启服务器 — 自动发现
# 3. 完成
```

## 项目结构

```
agent/
├── .env                     # API Key (不提交)
├── .env.example             # Key 模板
├── requirements.txt         # Python 依赖
├── CLAUDE.md                # Claude Code 配置
├── README.md                # 本文件
│
├── reference/               # 参考资料
│   └── scientific_paper_agent_langgraph.ipynb  # 原始 Notebook
│
├── simple_demo/             # Demo 1: 纯对话
│   ├── agent.py
│   └── 核心代码讲解.md
│
├── MCP/                     # Demo 2: MCP 工具调用
│   ├── mcp.py
│   ├── math_server.py
│   └── MCP代码讲解.md
│
└── paper_agent/             # Demo 3: 论文研究助手
    ├── state.py             # AgentState + Pydantic 模型
    ├── prompts.py           # 5 节点 Prompt（含工具切换策略）
    ├── tools.py             # 共享工具函数
    ├── graph.py             # LangGraph 工作流
    ├── main.py              # 命令行入口
    ├── server.py            # Web 服务入口
    ├── static/
    │   └── index.html       # 前端界面
    ├── plugins/             # 可拔插工具
    │   ├── __init__.py      # 插件发现引擎
    │   ├── semantic_scholar.py  # Semantic Scholar
    │   ├── arxiv_search.py      # arXiv
    │   ├── search_papers.py     # CORE API
    │   ├── download_paper.py    # PDF 下载
    │   ├── paper_translator.py  # 学术翻译
    │   └── ask_human_feedback.py # 人工反馈
    ├── downloads/           # 下载的 PDF
    ├── README.md            # 项目详解
    └── code.md              # 核心技术深度解析
```

## 共享约定

- 所有 Demo 用 `ChatOpenAI` 指向 `api.deepseek.com`，不依赖 OpenAI
- `.env` 在项目根目录，`load_dotenv()` 在各入口文件中调用
- 交互循环统一 `while True: input() → invoke() → print()`
- 退出命令统一 `quit`，部分 Demo 支持 `clear`/`hist`

## 技术栈

| 类别 | 库 |
|---|---|
| LLM 框架 | langchain >= 0.3, langchain-openai >= 0.2, langchain-core >= 0.3 |
| 工作流 | langgraph >= 0.2 |
| 工具协议 | mcp >= 1.0, langchain-mcp-adapters >= 0.1 |
| Web 服务 | fastapi >= 0.115, uvicorn >= 0.30 |
| PDF 处理 | pdfplumber >= 0.11 |
| 数据校验 | pydantic >= 2.0 |
| HTTP 客户端 | urllib3 >= 2.0 |

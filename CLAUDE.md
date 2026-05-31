# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

个人 Agent 学习项目，按主题分目录组织，每个目录是一个独立的 Demo。所有 Demo 使用 DeepSeek API（OpenAI 兼容协议），API Key 存放在项目根目录的 `.env` 中。

## 常用命令

```bash
# 安装依赖
pip install -r requirements.txt

# 运行基础会话代理
python simple_demo/agent.py

# 运行 MCP 工具代理
python MCP/mcp.py

# 运行科学论文研究助手 (命令行)
python -m paper_agent.main

# 运行科学论文研究助手 (Web 界面 — 本机)
python paper_agent/server.py
# 浏览器打开 http://127.0.0.1:8000

# 运行科学论文研究助手 (Web 界面 — 局域网可访问)
HOST=0.0.0.0 python paper_agent/server.py
# 局域网内其他设备通过本机 IP 访问
```

所有 Demo 从**项目根目录**的 `.env` 读取 API Key，运行时工作目录应在项目根。

## 架构

三个 Demo 体现一条学习路径：**纯对话 → 工具调用 → 多节点状态机**。

### simple_demo/ — 基础会话代理

纯 LLM 对话，没有外部工具。核心技术点：

- `ChatOpenAI(base_url="https://api.deepseek.com")` — 用 OpenAI 兼容协议对接 DeepSeek
- `ChatPromptTemplate` + `MessagesPlaceholder("history")` — system/human/history 三段式 prompt
- `RunnableWithMessageHistory` — 自动注入历史消息，自动追加新消息到存储
- `InMemoryChatMessageHistory` — 按 `session_id` 隔离的会话存储（dict 做命名空间）

调用链：`用户输入 → Prompt(系统+历史+输入) → DeepSeek → AIMessage → 自动写回历史`

### MCP/ — MCP 工具代理

在对话基础上增加工具调用能力，分两个文件：

**math_server.py（服务端）** — 用 `FastMCP` + `@mcp.tool()` 暴露三个工具（查学生/加学生/排名）。底层是内存 list 模拟数据库，所有工具返回统一格式 `{status, message, data}`。工具函数封装了查询过滤、数据校验、排序等逻辑——大模型只看工具签名，不接触数据源。

**mcp.py（客户端）** — 通过 `stdio_client` 启动服务端子进程，经 `load_mcp_tools()` 将 MCP 工具转为 LangChain BaseTool，再用 `create_tool_calling_agent` + `AgentExecutor` 构建 ReAct Agent。`agent_scratchpad` 占位符存放"思考→调用→结果"的中间步骤。

### 共享模式

- 所有 Demo 都用 `ChatOpenAI` 指向 `api.deepseek.com`，不直接依赖 OpenAI
- `.env` 在项目根，`load_dotenv()` 在各 Demo 文件中调用
- 交互循环统一为 `while True: input() → agent.invoke() → print()`
- 退出/清空等命令内嵌在交互循环中（`quit`/`clear`/`hist`），无独立 CLI 框架

### paper_agent/ — LangGraph 科学论文研究助手

五节点 StateGraph 工作流：decision_making → planning → agent(绑定工具) ⇄ tools → judge(自检)。模块化组织：`state.py`(状态定义+Pydantic模型)、`prompts.py`(5个节点的Prompt)、`tools.py`(CORE API封装+PDF解析)、`graph.py`(节点函数+路由+编译)、`main.py`(异步入口+流式输出)。

- **StateGraph**: `AgentState(TypedDict)` 在节点间流转，`add_messages` reducer 自动累积消息
- **条件路由**: `decision_making` 判闲聊→END / 研究→planning；`agent` 判有 tool_calls→tools / 无→judge；`judge` 判通过→END / 不通过→planning (最多2次)
- **结构化输出**: `with_structured_output(PydanticModel, method="function_calling")` 让 LLM 返回 JSON，用于路由决策
- **工具**: `bind_tools(tools)` 绑定 search_papers(CORE API) + download_paper(PDF解析) + ask_human_feedback
- **CORE API**: 免费学术论文检索 (136M+论文)，需在 core.ac.uk 申请 key（国内可直连）

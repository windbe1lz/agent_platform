# 多智能体协同系统 —— 企业级架构文档

## 整体架构

```
用户问答框（前端）
      │  POST /api/v1/agent/run
      ▼
┌─────────────┐
│  API Layer  │  api/routes.py  ← 只做参数校验和响应格式化
└──────┬──────┘
       │
┌──────▼──────┐
│Service Layer│  services/agent_service.py  ← 封装图调用逻辑
└──────┬──────┘
       │ graph.invoke()
┌──────▼──────────────────────────────────────────┐
│              LangGraph 图                        │
│                                                  │
│  START → [Supervisor] ──→ document_parser ──┐   │
│               ▲              report_writer  │   │
│               │              data_analyst  │   │
│               └──────────────qa_agent ─────┘   │
│               │                                  │
│          human_review (interrupt)                │
│               │                                  │
│             END                                  │
└──────────────────────────────────────────────────┘
```

## 目录说明

```
multi_agent_system/
├── state/
│   └── agent_state.py      # 全局共享 State（唯一数据源）
│
├── agents/
│   ├── registry.py         # Agent 注册表（新增 Agent 只需在此添加）
│   ├── base_agent.py       # BaseAgent 抽象类
│   ├── implementations.py  # 具体 Agent 实现（搬入原 LangChain 逻辑）
│   └── human_review.py     # Human-in-the-loop 节点（interrupt）
│
├── router/
│   ├── supervisor.py       # Supervisor 节点（调度大脑）
│   └── routing.py          # conditional_edges 路由函数
│
├── graph/
│   └── agent_graph.py      # 图的组装与编译
│
├── services/
│   └── agent_service.py    # Service 层（供 API 调用）
│
├── api/
│   ├── app.py              # FastAPI 应用入口
│   └── routes.py           # REST API 路由
│
└── config/
    └── settings.py         # 环境变量与配置
```

## 各层职责

| 层级 | 文件 | 职责 | 禁止做 |
|------|------|------|--------|
| State | `state/agent_state.py` | 定义数据结构 | 放业务逻辑 |
| Agent | `agents/implementations.py` | 执行单一业务任务 | 调用其他 Agent |
| Router | `router/supervisor.py` | 规划和路由 | 执行业务 |
| Graph | `graph/agent_graph.py` | 组装节点和边 | 放业务逻辑 |
| Service | `services/agent_service.py` | 封装图调用 | 直接处理 HTTP |
| API | `api/routes.py` | HTTP 入口 | 调用图 |

## 新增一个 Agent 的步骤（3步）

### Step 1：在 `agents/registry.py` 中注册
```python
"my_new_agent": AgentMeta(
    name="my_new_agent",
    display_name="我的新能力",
    description="当用户需要XXX时调用此 agent",  # 这段描述直接影响 Supervisor 的路由准确性
    input_keys=["context.parsed_documents"],
    output_keys=["context.my_result"],
    tags=["xxx"],
),
```

### Step 2：在 `agents/implementations.py` 中实现
```python
class MyNewAgent(BaseAgent):
    agent_name = "my_new_agent"

    def execute(self, state: AgentState) -> dict:
        # 把原来的 LangChain 链逻辑放在这里
        result = your_original_chain.run(...)
        return {"result": result}
```

### Step 3：在 `build_agent()` 工厂方法中注册
```python
mapping = {
    ...
    "my_new_agent": MyNewAgent,
}
```

**无需修改图、路由、API 任何其他代码。**

## 前端对接方式

### 普通消息（无文件）
```http
POST /api/v1/agent/run
{
  "user_input": "分析一下最近的销售趋势",
  "thread_id": "可选，不填则自动生成"
}
```

### 带文件上传
```http
POST /api/v1/agent/run-with-files
Content-Type: multipart/form-data

user_input=帮我把这些卷宗整理成报告
files=@卷宗1.pdf
files=@卷宗2.pdf
```

### 人工审核回调（status=interrupted 时）
```http
POST /api/v1/agent/resume
{
  "thread_id": "上一步返回的 thread_id",
  "human_feedback": "通过" | "请在第3页补充当事人信息"
}
```

### 查询进度
```http
GET /api/v1/agent/state/{thread_id}
```

## 前端交互逻辑

```
发送消息
   │
   ▼
POST /run → { status: "completed" }  →  直接展示结果
           → { status: "interrupted" } →  展示审核面板
                                            用户填写意见
                                            POST /resume
                                              │
                                              ▼
                                        { status: "completed" }
```

## 迁移原有 LangChain 代码

原来你的代码可能是这样：
```python
# 原来：封装成接口，前端手动选择
@app.post("/api/parse_document")
def parse_document(files):
    chain = your_parse_chain
    return chain.run(files)
```

迁移后：
```python
# 新：把 chain.run() 的逻辑放进 BaseAgent.execute()
class DocumentParserAgent(BaseAgent):
    agent_name = "document_parser"
    def execute(self, state):
        chain = your_parse_chain  # 原来的链直接复用
        result = chain.run(state.uploaded_files)
        return {"result": result}
```

原有的所有 LangChain 链（Chain、AgentExecutor、Tool 等）**无需重写**，直接在 `execute()` 方法内调用即可。

## 生产部署注意事项

1. **Checkpointer**：将 `MemorySaver` 替换为 `langgraph-checkpoint-postgres` + PostgreSQL，支持多实例和断点续传。
2. **Supervisor 模型**：建议使用 GPT-4o 或更强模型，路由准确性直接影响整体效果。
3. **并发**：每个 `thread_id` 是独立的图实例，天然支持多用户并发。
4. **监控**：在 `BaseAgent.__call__()` 中加入 OpenTelemetry trace，追踪每个 Agent 的耗时。
5. **流式输出**：将 `graph.invoke()` 换成 `graph.astream_events()`，逐步推送中间状态给前端。

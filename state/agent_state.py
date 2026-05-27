"""
state/agent_state.py
全局共享状态 —— LangGraph 所有节点通过该 State 传递数据。
原则：State 只存数据，不放任何业务逻辑。
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ── 单条消息结构（兼容 OpenAI message 格式）──────────────────────────────────
class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "tool", "system"]
    content: str
    name: Optional[str] = None          # tool name（role=tool 时填写）
    tool_call_id: Optional[str] = None  # 对应 tool_call 的 id


# ── 上传文件元数据 ────────────────────────────────────────────────────────────
class UploadedFile(BaseModel):
    file_id: str
    filename: str
    content_type: str
    s3_key: Optional[str] = None       # 存储路径，按需替换成 OSS / MinIO
    parsed_text: Optional[str] = None  # 解析后的文本（由 document_parser agent 填充）


# ── 中间产物 ──────────────────────────────────────────────────────────────────
class AgentOutput(BaseModel):
    agent_name: str
    result: Any
    metadata: dict = Field(default_factory=dict)


# ── 主 State（所有节点共享）──────────────────────────────────────────────────
class AgentState(BaseModel):
    # --- 对话历史（使用 add_messages reducer，支持并发追加）---
    messages: Annotated[list[ChatMessage], add_messages] = Field(default_factory=list)

    # --- 用户原始输入 ---
    user_input: str = ""

    # --- 上传文件列表 ---
    uploaded_files: list[UploadedFile] = Field(default_factory=list)

    # --- Supervisor 路由决策 ---
    next_agent: Optional[str] = None   # supervisor 决定下一个执行的 agent
    plan: list[str] = Field(default_factory=list)   # 完整执行计划（有序列表）
    plan_index: int = 0                             # 当前执行到第几步

    # --- 各 agent 的输出产物（按 agent_name 索引）---
    agent_outputs: Annotated[dict[str, AgentOutput], operator.or_] = Field(default_factory=dict)

    # --- 全局上下文（跨 agent 共享的中间变量）---
    context: dict[str, Any] = Field(default_factory=dict)

    # --- 流程控制 ---
    requires_human_review: bool = False   # 是否需要人工审核（触发 interrupt）
    human_feedback: Optional[str] = None # 人工回填的意见
    error: Optional[str] = None          # 节点异常时记录错误信息
    is_finished: bool = False            # 终止标志


# ── 类型别名，方便 graph 节点函数签名 ────────────────────────────────────────
StateUpdate = dict[str, Any]

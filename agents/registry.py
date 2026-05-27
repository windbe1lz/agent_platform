"""
agents/registry.py
Agent 注册中心 —— 统一声明所有可用 Agent 的元信息。
Supervisor 通过此表做路由决策，新增 Agent 只需在此注册，无需改动 graph。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class AgentMeta:
    name: str               # 唯一标识，与 graph node 名称一致
    display_name: str       # 界面展示名称
    description: str        # 给 Supervisor LLM 看的能力描述（越精准路由越准）
    input_keys: list[str]   # 从 State 中读取的字段名
    output_keys: list[str]  # 写回 State 的字段名
    requires_files: bool = False    # 是否依赖上传文件
    can_interrupt: bool = False     # 是否支持人工介入（interrupt）
    tags: list[str] = field(default_factory=list)


# ── 注册所有 Agent ────────────────────────────────────────────────────────────
AGENT_REGISTRY: dict[str, AgentMeta] = {

    "document_parser": AgentMeta(
        name="document_parser",
        display_name="卷宗/文档解析",
        description=(
            "负责解析用户上传的 PDF、Word、图片等文件，"
            "提取结构化文本内容，输出 parsed_text 供后续 agent 使用。"
            "当用户上传了文件并需要读取内容时，必须优先调用此 agent。"
        ),
        input_keys=["uploaded_files"],
        output_keys=["agent_outputs.document_parser", "context.parsed_documents"],
        requires_files=True,
        tags=["parse", "document", "ocr"],
    ),

    "report_writer": AgentMeta(
        name="report_writer",
        display_name="报告撰写",
        description=(
            "根据结构化的文档内容或分析结果，生成专业报告。"
            "依赖 document_parser 或 data_analyst 的输出，"
            "当用户要求'生成报告''整理成报告'时调用。"
        ),
        input_keys=["context.parsed_documents", "context.analysis_result"],
        output_keys=["agent_outputs.report_writer", "context.final_report"],
        can_interrupt=True,   # 报告生成后需人工确认再发送
        tags=["report", "writing", "summary"],
    ),

    "data_analyst": AgentMeta(
        name="data_analyst",
        display_name="数据分析",
        description=(
            "对结构化数据进行统计分析、趋势判断、异常检测，"
            "当用户提到'分析数据''统计''趋势'时调用。"
        ),
        input_keys=["context.parsed_documents", "uploaded_files"],
        output_keys=["agent_outputs.data_analyst", "context.analysis_result"],
        tags=["analysis", "statistics", "data"],
    ),

    "qa_agent": AgentMeta(
        name="qa_agent",
        display_name="智能问答",
        description=(
            "基于已有上下文或知识库回答用户的具体问题，"
            "当用户提出明确问题且不需要文件处理或报告生成时调用。"
        ),
        input_keys=["user_input", "context"],
        output_keys=["agent_outputs.qa_agent"],
        tags=["qa", "chat", "knowledge"],
    ),

    # ── 在此追加新 Agent，无需改动其他文件 ──────────────────────────────────
}


def get_agent_meta(name: str) -> AgentMeta:
    if name not in AGENT_REGISTRY:
        raise KeyError(f"Agent '{name}' 未注册，请先在 agents/registry.py 中添加。")
    return AGENT_REGISTRY[name]


def list_agents_for_supervisor() -> str:
    """生成给 Supervisor LLM 的 Agent 能力描述列表（prompt 片段）"""
    lines = []
    for meta in AGENT_REGISTRY.values():
        lines.append(f"- [{meta.name}]: {meta.description}")
    return "\n".join(lines)

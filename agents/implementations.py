"""
agents/implementations.py
具体 Agent 实现。每个 Agent 只需继承 BaseAgent、实现 async execute()。
"""
from __future__ import annotations

import logging
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from agents.base_agent import BaseAgent
from state.agent_state import AgentState
from config.settings import settings
from prompts.prompt_loader import load_prompt

logger = logging.getLogger(__name__)


# ── 1. 文档解析 Agent ─────────────────────────────────────────────────────────
class DocumentParserAgent(BaseAgent):
    agent_name = "document_parser"

    def __init__(self):
        super().__init__()
        # 覆盖模型配置（基类已创建，此处可调温控）
        self.llm = ChatOpenAI(
            base_url=settings.openai_base_url,
            model=settings.agent_model,
            temperature=0,
            api_key=settings.openai_api_key,
        )

    async def execute(self, state: AgentState) -> dict[str, Any]:
        if not state.uploaded_files:
            raise ValueError("document_parser: 没有上传文件可解析")

        parsed_docs = []
        for file in state.uploaded_files:
            if file.parsed_text:
                parsed_docs.append({
                    "filename": file.filename,
                    "content": file.parsed_text,
                })
            else:
                system_prompt = load_prompt("agents.document_parser")
                response = await self.llm.ainvoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=f"文件名：{file.filename}\n文件内容（已提取文本）：\n{file.parsed_text or '（待接入解析器）'}"),
                ])
                parsed_docs.append({
                    "filename": file.filename,
                    "content": response.content,
                })

        return {
            "result": parsed_docs,
            "metadata": {"file_count": len(parsed_docs)},
            "context": {"parsed_documents": parsed_docs},
        }


# ── 2. 报告撰写 Agent ─────────────────────────────────────────────────────────
class ReportWriterAgent(BaseAgent):
    agent_name = "report_writer"

    def __init__(self):
        super().__init__()
        self.llm = ChatOpenAI(
            base_url=settings.openai_base_url,
            model=settings.agent_model,
            temperature=0.3,
            api_key=settings.openai_api_key,
        )

    async def execute(self, state: AgentState) -> dict[str, Any]:
        parsed_docs = state.context.get("parsed_documents", [])
        if not parsed_docs:
            raise ValueError("report_writer: 没有可用的解析文档，请先运行 document_parser")

        human_feedback = state.human_feedback or ""
        revision_instruction = f"\n\n【人工修订意见】：{human_feedback}" if human_feedback else ""

        docs_text = "\n\n".join(
            [f"【{d['filename']}】\n{d['content']}" for d in parsed_docs]
        )

        system_prompt = load_prompt("agents.report_writer")
        response = await self.llm.ainvoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"卷宗内容：\n{docs_text}{revision_instruction}"),
        ])

        return {
            "result": response.content,
            "metadata": {"doc_count": len(parsed_docs), "revised": bool(human_feedback)},
            "context": {"final_report": response.content},
        }


# ── 3. 数据分析 Agent ─────────────────────────────────────────────────────────
class DataAnalystAgent(BaseAgent):
    agent_name = "data_analyst"

    def __init__(self):
        super().__init__()
        self.llm = ChatOpenAI(
            base_url=settings.openai_base_url,
            model=settings.agent_model,
            temperature=0,
            api_key=settings.openai_api_key,
        )

    async def execute(self, state: AgentState) -> dict[str, Any]:
        parsed_docs = state.context.get("parsed_documents", [])
        docs_text = "\n\n".join([f"【{d['filename']}】\n{d['content']}" for d in parsed_docs])

        system_prompt = load_prompt("agents.data_analyst")
        response = await self.llm.ainvoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=docs_text),
        ])

        return {
            "result": response.content,
            "context": {"analysis_result": response.content},
        }


# ── 4. 通用问答 Agent ─────────────────────────────────────────────────────────
class QAAgent(BaseAgent):
    agent_name = "qa_agent"

    def __init__(self):
        super().__init__()
        self.llm = ChatOpenAI(
            base_url=settings.openai_base_url,
            model=settings.agent_model,
            temperature=0.3,
            api_key=settings.openai_api_key,
        )

    async def execute(self, state: AgentState) -> dict[str, Any]:
        context_text = "\n".join([f"{k}: {v}" for k, v in state.context.items()])
        system_prompt_template = load_prompt("agents.qa_agent")

        response = await self.llm.ainvoke([
            SystemMessage(content=system_prompt_template.format(context_text=context_text)),
            HumanMessage(content=state.user_input),
        ])
        return {"result": response.content}


# ── Agent 工厂 ─────────────────────────────────────────────────────────────────
def build_agent(name: str) -> BaseAgent:
    mapping = {
        "document_parser": DocumentParserAgent,
        "report_writer": ReportWriterAgent,
        "data_analyst": DataAnalystAgent,
        "qa_agent": QAAgent,
    }
    if name not in mapping:
        raise KeyError(f"未找到 Agent 实现: {name}")
    return mapping[name]()

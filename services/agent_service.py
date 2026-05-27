"""
services/agent_service.py
Service 层：封装 LangGraph 图的调用，对外暴露简洁的异步方法。

核心方法：
- run()        异步发起对话，返回结果或 interrupt payload
- run_stream() 流式执行（SSE），逐步推送中间状态
- resume()     异步人工审核后恢复执行
- get_state()  查询某个会话的当前状态
"""
from __future__ import annotations

import logging
import uuid
from typing import Any, AsyncGenerator, Optional

from langgraph.types import Command

from graph.agent_graph import get_graph
from state.agent_state import AgentState, UploadedFile

logger = logging.getLogger(__name__)


class AgentService:

    def __init__(self):
        self.graph = get_graph()

    # ── 首次发起请求（异步）────────────────────────────────────────────────────
    async def run(
        self,
        user_input: str,
        uploaded_files: list[dict] | None = None,
        thread_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        发起一次多智能体任务（异步）。
        返回：
          {
            "thread_id": "...",
            "status": "completed" | "interrupted",
            "result": {...},
            "interrupt_payload": {...},
          }
        """
        thread_id = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        files = [UploadedFile(**f) for f in (uploaded_files or [])]
        initial_state = AgentState(
            user_input=user_input,
            uploaded_files=files,
        )

        logger.info(f"[Service] 启动任务 thread_id={thread_id}, input={user_input[:50]}")

        try:
            final_state = await self.graph.ainvoke(initial_state, config=config)
        except Exception as e:
            logger.error(f"[Service] 图执行异常: {e}")
            raise

        if await self._has_interrupt(thread_id):
            return self._format_interrupted(thread_id, final_state)

        return self._format_result(thread_id, final_state)

    # ── 流式执行（SSE）─────────────────────────────────────────────────────────
    async def run_stream(
        self,
        user_input: str,
        uploaded_files: list[dict] | None = None,
        thread_id: Optional[str] = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """流式执行多智能体任务，逐步推送中间状态给前端"""
        thread_id = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        files = [UploadedFile(**f) for f in (uploaded_files or [])]
        initial_state = AgentState(
            user_input=user_input,
            uploaded_files=files,
        )

        logger.info(f"[Service] 流式启动 thread_id={thread_id}")

        try:
            async for event in self.graph.astream_events(initial_state, config=config, version="v2"):
                kind = event.get("event")

                if kind == "on_chain_start" and event.get("name") == "supervisor":
                    yield {"event": "supervisor_start", "thread_id": thread_id}

                elif kind == "on_chain_start" and event.get("name") in [
                    "document_parser", "report_writer", "data_analyst", "qa_agent"
                ]:
                    yield {
                        "event": "agent_start",
                        "thread_id": thread_id,
                        "agent": event["name"],
                    }

                elif kind == "on_chain_end" and event.get("name") in [
                    "document_parser", "report_writer", "data_analyst", "qa_agent"
                ]:
                    output = event.get("data", {}).get("output", {})
                    yield {
                        "event": "agent_done",
                        "thread_id": thread_id,
                        "agent": event["name"],
                        "output_preview": str(output.get("result", output))[:300] if isinstance(output, dict) else str(output)[:300],
                    }

                elif kind == "on_chain_end" and event.get("name") == "supervisor":
                    yield {
                        "event": "supervisor_done",
                        "thread_id": thread_id,
                    }

                elif kind == "on_chain_start" and event.get("name") == "human_review":
                    yield {
                        "event": "human_review_pending",
                        "thread_id": thread_id,
                    }
        except Exception as e:
            yield {"event": "error", "thread_id": thread_id, "error": str(e)}
            return

        final_state = self.graph.get_state(config)
        if final_state and final_state.values:
            yield {
                "event": "completed",
                "thread_id": thread_id,
                "result": self._extract_values(final_state.values),
            }

    # ── 人工审核后恢复执行（异步）───────────────────────────────────────────────
    async def resume(self, thread_id: str, human_feedback: str) -> dict[str, Any]:
        """向暂停的图注入人工反馈，异步恢复执行"""
        config = {"configurable": {"thread_id": thread_id}}
        logger.info(f"[Service] 恢复任务 thread_id={thread_id}")

        try:
            final_state = await self.graph.ainvoke(
                Command(resume=human_feedback),
                config=config,
            )
        except Exception as e:
            logger.error(f"[Service] 恢复执行异常: {e}")
            raise

        if await self._has_interrupt(thread_id):
            return self._format_interrupted(thread_id, final_state)

        return self._format_result(thread_id, final_state)

    # ── 查询会话状态 ──────────────────────────────────────────────────────────
    async def get_state(self, thread_id: str) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await self.graph.aget_state(config)
        if not snapshot or not snapshot.values:
            return {"error": "thread_id 不存在"}

        state = snapshot.values
        if hasattr(state, "model_dump"):
            state_dict = state.model_dump()
        elif isinstance(state, dict):
            state_dict = state
        else:
            state_dict = vars(state)

        return {
            "thread_id": thread_id,
            "plan": state_dict.get("plan", []),
            "plan_index": state_dict.get("plan_index", 0),
            "completed_agents": list(state_dict.get("agent_outputs", {}).keys()),
            "requires_human_review": state_dict.get("requires_human_review", False),
            "is_finished": state_dict.get("is_finished", False),
            "next_node": str(snapshot.next) if snapshot.next else None,
        }

    # ── 内部方法 ──────────────────────────────────────────────────────────────

    async def _has_interrupt(self, thread_id: str) -> bool:
        config = {"configurable": {"thread_id": thread_id}}
        state = await self.graph.aget_state(config)
        if state and state.next:
            next_val = state.next
            if isinstance(next_val, tuple) and "human_review" in next_val:
                return True
        return False

    def _format_interrupted(self, thread_id: str, state: Any) -> dict[str, Any]:
        values = self._extract_values(state)
        agent_outputs = values.get("agent_outputs", {})
        last_output = None
        if agent_outputs:
            last_agent = list(agent_outputs.keys())[-1]
            output = agent_outputs[last_agent]
            if hasattr(output, "result"):
                last_output = output.result
            elif isinstance(output, dict):
                last_output = output.get("result")

        return {
            "thread_id": thread_id,
            "status": "interrupted",
            "interrupt_payload": {
                "message": "请审核以下内容并提供反馈（直接回复'通过'或填写修改意见）：",
                "content_to_review": last_output,
                "plan": values.get("plan", []),
                "plan_progress": f"{values.get('plan_index', 0)}/{len(values.get('plan', []))}",
            },
        }

    def _format_result(self, thread_id: str, state: Any) -> dict[str, Any]:
        values = self._extract_values(state)
        agent_outputs = values.get("agent_outputs", {})
        context = values.get("context", {})

        serialized_outputs = {}
        for k, v in agent_outputs.items():
            if hasattr(v, "result"):
                serialized_outputs[k] = {"result": v.result}
            elif isinstance(v, dict):
                serialized_outputs[k] = {"result": v.get("result")}
            else:
                serialized_outputs[k] = {"result": str(v)}

        return {
            "thread_id": thread_id,
            "status": "completed",
            "result": {
                "final_report": context.get("final_report"),
                "analysis_result": context.get("analysis_result"),
                "agent_outputs": serialized_outputs,
            },
            "plan": values.get("plan", []),
            "plan_index": values.get("plan_index", 0),
            "error": values.get("error"),
        }

    @staticmethod
    def _extract_values(state: Any) -> dict[str, Any]:
        if hasattr(state, "model_dump"):
            return state.model_dump()
        elif isinstance(state, dict):
            return state
        elif hasattr(state, "values"):
            inner = state.values
            if hasattr(inner, "model_dump"):
                return inner.model_dump()
            return dict(inner) if hasattr(inner, "__dict__") else inner
        return dict(state) if hasattr(state, "__dict__") else state


# ── 单例 ─────────────────────────────────────────────────────────────────────
_service_instance: Optional[AgentService] = None


def get_agent_service() -> AgentService:
    global _service_instance
    if _service_instance is None:
        _service_instance = AgentService()
    return _service_instance

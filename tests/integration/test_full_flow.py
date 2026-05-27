"""
tests/integration/test_full_flow.py
端到端集成测试 —— 从 API 到 Agent 执行全链路（异步）。
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestFullFlow:
    """全链路测试（mock LLM）"""

    @pytest.mark.asyncio
    @patch("graph.agent_graph.ChatOpenAI")
    @patch("router.supervisor.ChatOpenAI")
    @patch("agents.implementations.ChatOpenAI")
    async def test_run_simple_qa(self, mock_agent_llm, mock_supervisor_llm, mock_graph_llm):
        """模拟简单问答全流程（异步）"""
        from services.agent_service import AgentService
        from graph.agent_graph import reset_graph

        reset_graph()

        # Mock Supervisor 返回
        from router.supervisor import SupervisorDecision
        mock_structured = MagicMock()
        mock_structured.ainvoke = AsyncMock(return_value=SupervisorDecision(
            plan=["qa_agent"], next_agent="qa_agent", is_finished=False
        ))
        mock_supervisor_llm.return_value.with_structured_output.return_value = mock_structured

        # Mock QAAgent 返回（使用 ainvoke）
        mock_agent = MagicMock()
        mock_agent.ainvoke = AsyncMock(return_value=MagicMock(content="你好，有什么可以帮你？"))
        mock_agent_llm.return_value = mock_agent

        service = AgentService()
        result = await service.run(user_input="你好")

        assert result["thread_id"]
        assert result["status"] == "completed"

    def test_state_serialization(self):
        """AgentState 可正常序列化"""
        from state.agent_state import AgentState, AgentOutput

        state = AgentState(
            user_input="测试",
            plan=["qa_agent"],
            plan_index=0,
            agent_outputs={
                "qa_agent": AgentOutput(agent_name="qa_agent", result="测试结果"),
            },
            context={"qa_agent_result": "测试结果"},
        )

        d = state.model_dump()
        assert d["user_input"] == "测试"
        assert d["plan"] == ["qa_agent"]
        assert "qa_agent" in d["agent_outputs"]

    def test_uploaded_file_creation(self):
        """UploadedFile 模型正常"""
        from state.agent_state import UploadedFile

        file = UploadedFile(
            file_id="123",
            filename="test.pdf",
            content_type="application/pdf",
            parsed_text="这是内容",
        )
        assert file.file_id == "123"
        assert file.filename == "test.pdf"

    def test_reset_graph(self):
        """reset_graph 正常清理"""
        from graph.agent_graph import reset_graph, get_graph

        reset_graph()
        g1 = get_graph()
        reset_graph()
        g2 = get_graph()
        assert g1 is not g2

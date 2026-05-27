"""
tests/unit/test_supervisor.py
Supervisor 路由决策单元测试。
"""
import pytest
from unittest.mock import MagicMock, patch

from state.agent_state import AgentState
from router.supervisor import SupervisorNode, SupervisorDecision
from agents.registry import AGENT_REGISTRY


class TestSupervisorDecision:
    def test_decision_model_valid(self):
        """SupervisorDecision 模型可正常实例化"""
        decision = SupervisorDecision(
            plan=["document_parser", "report_writer"],
            next_agent="document_parser",
            is_finished=False,
        )
        assert decision.plan == ["document_parser", "report_writer"]
        assert decision.next_agent == "document_parser"
        assert not decision.is_finished

    def test_decision_model_defaults(self):
        """默认值正确"""
        decision = SupervisorDecision()
        assert decision.plan == []
        assert decision.next_agent is None
        assert decision.plan_adjusted is False


class TestSupervisorNode:
    def test_extract_json_from_code_block(self):
        """从 ```json...``` 代码块提取 JSON"""
        text = """答案是：
```json
{"plan": ["qa_agent"], "next_agent": "qa_agent", "is_finished": false}
```
"""
        extracted = SupervisorNode._extract_json(text)
        assert extracted is not None
        import json
        data = json.loads(extracted)
        assert data["plan"] == ["qa_agent"]

    def test_extract_json_plain(self):
        """从纯文本提取 JSON"""
        text = '直接输出 {"next_agent": "qa_agent", "is_finished": true} 结束'
        extracted = SupervisorNode._extract_json(text)
        assert extracted is not None

    def test_extract_json_no_match(self):
        """无 JSON 返回 None"""
        assert SupervisorNode._extract_json("没有 JSON 的文本") is None

    def test_build_context_summary(self):
        """上下文摘要构造正确"""
        state = AgentState(
            user_input="分析这些文件",
            plan=["document_parser", "report_writer"],
            plan_index=0,
            uploaded_files=[],
        )
        node = SupervisorNode.__new__(SupervisorNode)
        summary = node._build_context_summary(state)
        assert "分析这些文件" not in summary  # context summary 不包含原始输入
        assert "document_parser" in summary

    @pytest.mark.asyncio
    @patch("router.supervisor.ChatOpenAI")
    async def test_run_with_mock_llm(self, mock_llm_class):
        """模拟 LLM 返回，验证 Supervisor 流程"""
        from unittest.mock import AsyncMock

        mock_llm = MagicMock()
        mock_llm_class.return_value = mock_llm

        decision = SupervisorDecision(
            plan=["qa_agent"],
            next_agent="qa_agent",
            is_finished=False,
        )
        mock_llm.with_structured_output.return_value = mock_llm
        mock_llm.ainvoke = AsyncMock(return_value=decision)

        state = AgentState(user_input="介绍一下这个系统")
        supervisor = SupervisorNode(llm=mock_llm)
        result = await supervisor.run(state)

        assert result["next_agent"] == "qa_agent"
        assert result["plan"] == ["qa_agent"]
        assert result["is_finished"] is False


class TestRegistry:
    def test_all_agents_registered(self):
        """确保默认的 4 个 Agent 都已注册"""
        assert "document_parser" in AGENT_REGISTRY
        assert "report_writer" in AGENT_REGISTRY
        assert "data_analyst" in AGENT_REGISTRY
        assert "qa_agent" in AGENT_REGISTRY

    def test_agent_meta_structure(self):
        """AgentMeta 结构完整"""
        for name, meta in AGENT_REGISTRY.items():
            assert meta.name == name
            assert meta.display_name
            assert meta.description  # 这个影响 Supervisor 路由准确性

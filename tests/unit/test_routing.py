"""
tests/unit/test_routing.py
路由逻辑单元测试。
"""
import pytest
from state.agent_state import AgentState
from router.routing import (
    route_after_supervisor,
    route_after_agent,
    route_after_human_review,
    NODE_END,
    NODE_HUMAN_REVIEW,
    NODE_SUPERVISOR,
)


class TestRouteAfterSupervisor:
    def test_finished_routes_to_end(self):
        state = AgentState(is_finished=True, user_input="test")
        assert route_after_supervisor(state) == NODE_END

    def test_human_review_routes_to_review(self):
        state = AgentState(
            requires_human_review=True,
            user_input="test",
        )
        assert route_after_supervisor(state) == NODE_HUMAN_REVIEW

    def test_normal_routes_to_next_agent(self):
        state = AgentState(
            next_agent="qa_agent",
            user_input="test",
            plan=["qa_agent"],
        )
        assert route_after_supervisor(state) == "qa_agent"

    def test_empty_next_agent_ends(self):
        state = AgentState(next_agent=None, user_input="test")
        assert route_after_supervisor(state) == NODE_END


class TestRouteAfterAgent:
    def test_error_routes_to_end(self):
        state = AgentState(error="something wrong", user_input="test")
        assert route_after_agent(state) == NODE_END

    def test_success_routes_to_supervisor(self):
        state = AgentState(user_input="test")
        assert route_after_agent(state) == NODE_SUPERVISOR


class TestRouteAfterHumanReview:
    def test_with_feedback_routes_to_supervisor(self):
        state = AgentState(user_input="test", human_feedback="通过")
        assert route_after_human_review(state) == NODE_SUPERVISOR

    def test_without_feedback_ends(self):
        state = AgentState(user_input="test", human_feedback=None)
        assert route_after_human_review(state) == NODE_END

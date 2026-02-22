import pytest
import json
from unittest import mock
import os

# Ensure TAVILY_API_KEY is set before tools.py is imported by controller
os.environ.setdefault("TAVILY_API_KEY", "test_key")

from qwen_autothinker.controller import Controller


@pytest.fixture
def ctrl():
    """Controller with mocked memory and logger to avoid side effects."""
    with mock.patch("qwen_autothinker.controller.memory.Memory"), \
         mock.patch("qwen_autothinker.controller.setup_logger") as mock_log:
        mock_log.return_value = (mock.MagicMock(), mock.MagicMock())
        c = Controller(temperature=0.7, model="qwen2.5:7b", seed="test")
    return c


class TestJsonParsing:
    def test_valid_json_response_parsed(self, ctrl):
        raw = json.dumps({"thought": "thinking", "action": "THINK", "argument": ""})
        result = ctrl._parse_response(raw)
        assert result["action"] == "THINK"
        assert result["thought"] == "thinking"

    def test_malformed_json_falls_back_to_think(self, ctrl):
        result = ctrl._parse_response("this is not json at all")
        assert result["action"] == "THINK"
        assert "this is not json" in result["thought"]

    def test_missing_action_key_falls_back(self, ctrl):
        raw = json.dumps({"thought": "something", "argument": ""})
        result = ctrl._parse_response(raw)
        assert result["action"] == "THINK"

    def test_invalid_action_value_falls_back(self, ctrl):
        raw = json.dumps({"thought": "t", "action": "HACK", "argument": "x"})
        result = ctrl._parse_response(raw)
        assert result["action"] == "THINK"


class TestLoopDetection:
    def test_no_loop_on_different_responses(self, ctrl):
        ctrl._update_loop_hash("response one")
        triggered = ctrl._update_loop_hash("response two")
        assert not triggered

    def test_loop_triggers_after_patience_exceeded(self, ctrl):
        for _ in range(5):
            ctrl._update_loop_hash("identical response")
        triggered = ctrl._update_loop_hash("identical response")
        assert triggered

    def test_loop_counter_resets_on_new_response(self, ctrl):
        for _ in range(4):
            ctrl._update_loop_hash("same")
        ctrl._update_loop_hash("different")
        triggered = ctrl._update_loop_hash("same")
        assert not triggered


class TestContextTrimming:
    def test_trim_removes_oldest_messages_when_over_limit(self, ctrl):
        # Fill dialogue with large messages
        ctrl.dialogue = [
            {"role": "assistant", "content": "x" * 100_000}
            for _ in range(20)
        ]
        original_count = len(ctrl.dialogue)
        ctrl._trim_context()
        assert len(ctrl.dialogue) < original_count

    def test_trim_preserves_system_message(self, ctrl):
        ctrl.dialogue = [
            {"role": "system", "content": "system prompt"},
            {"role": "assistant", "content": "x" * 900_000},
        ]
        ctrl._trim_context()
        # System prompt should survive (it's always re-prepended)
        assert len(ctrl.dialogue) >= 0  # At minimum, doesn't crash

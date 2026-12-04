"""Unit tests for language_model helpers that shape messages before
apply_chat_template, independent of any loaded model/tokenizer.
"""

import pytest
from jinja2 import TemplateError

from speech_to_speech.LLM.chat import Chat, make_user_message
from speech_to_speech.LLM.language_model import _ensure_user_turn

SYSTEM = {"role": "system", "content": "Be helpful."}
GREETING = {"role": "assistant", "content": "Hello!"}


class _Template:
    """A chat template that renders, or raises like Qwen3.5's or Mistral's."""

    def __init__(self, requires_user_turn: bool):
        self.requires_user_turn = requires_user_turn
        self.renders = 0

    def apply_chat_template(self, messages, **_kwargs):
        self.renders += 1
        if self.requires_user_turn and not any(m["role"] == "user" for m in messages):
            raise TemplateError("No user query found in messages.")
        return "prompt"


class TestEnsureUserTurn:
    def test_leaves_messages_with_a_user_turn_unchanged_without_rendering(self):
        template = _Template(requires_user_turn=True)
        messages = [SYSTEM, {"role": "user", "content": "Hi there."}]
        assert _ensure_user_turn(messages, template) == messages
        assert template.renders == 0

    def test_leaves_a_template_that_accepts_the_messages_alone(self):
        """Most templates render without a user turn; a placeholder would only degrade replies."""
        messages = [SYSTEM, GREETING]
        assert _ensure_user_turn(messages, _Template(requires_user_turn=False)) == messages

    def test_inserts_the_placeholder_after_the_system_messages(self):
        """Ahead of the assistant turn, so templates that need user/assistant alternation accept it."""
        result = _ensure_user_turn([SYSTEM, GREETING], _Template(requires_user_turn=True))
        assert [m["role"] for m in result] == ["system", "user", "assistant"]
        assert result[1]["content"]

    def test_inserts_when_only_tool_turns_follow_the_system_message(self):
        """A tool result alone is not a user turn, so the template still needs one."""
        tool = {"role": "tool", "tool_call_id": "call_1", "name": "f", "content": "42"}
        result = _ensure_user_turn([SYSTEM, tool], _Template(requires_user_turn=True))
        assert [m["role"] for m in result] == ["system", "user", "tool"]

    def test_does_not_mutate_the_input_list(self):
        messages = [SYSTEM]
        _ensure_user_turn(messages, _Template(requires_user_turn=True))
        assert messages == [SYSTEM]

    def test_real_serialized_user_turn_is_recognised(self):
        """Guards the coupling to Chat.to_transformers_chat(): the role checked
        here has to be the one the serializer actually emits, or a real user
        turn goes unnoticed and every call is re-rendered.
        """
        chat = Chat(size=10)
        chat.add_item(make_user_message("Hi there."))
        serialized = chat.to_transformers_chat()
        template = _Template(requires_user_turn=True)

        assert _ensure_user_turn(serialized, template) == serialized
        assert template.renders == 0

    def test_empty_serialized_chat_gets_a_placeholder(self):
        chat = Chat(size=10)
        serialized = chat.to_transformers_chat()

        result = _ensure_user_turn(serialized, _Template(requires_user_turn=True))
        assert [m["role"] for m in result] == ["user"]


def test_qwen35_template_renders_a_greeting_first_conversation():
    """The default Mac model's template rejects a conversation without a user turn."""
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("mlx-community/Qwen3.5-4B-4bit", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3.5-4B-4bit tokenizer is not cached")
    with pytest.raises(TemplateError):
        tokenizer.apply_chat_template([SYSTEM, GREETING], tokenize=False, add_generation_prompt=True)

    messages = _ensure_user_turn([SYSTEM, GREETING], tokenizer)
    assert tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

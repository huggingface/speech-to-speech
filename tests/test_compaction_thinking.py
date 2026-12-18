from threading import Lock
from types import SimpleNamespace

import pytest
import torch

import speech_to_speech.LLM.language_model as language_model
from speech_to_speech.LLM.language_model import LanguageModelHandler, VisionLanguageModelHandler


class ThinkingTemplate:
    """Qwen3-style template that opens a reasoning block unless enable_thinking is False."""

    def __init__(self):
        self.prompts = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True, **_):
        prompt = "".join(f"<|im_start|>{m['role']} {m['content']}<|im_end|>" for m in messages)
        if add_generation_prompt:
            prompt += "<|im_start|>assistant<think>" + ("</think>" if not enable_thinking else "")
        self.prompts.append(prompt)
        return prompt

    def __call__(self, **_):
        return SimpleNamespace(to=lambda device: {"input_ids": torch.zeros((1, 1), dtype=torch.long)})

    def decode(self, ids, **_):
        return "{}"


@pytest.mark.parametrize("handler_cls", [LanguageModelHandler, VisionLanguageModelHandler])
@pytest.mark.parametrize("backend", ["mlx", "transformers"])
def test_compaction_prompt_disables_thinking(handler_cls, backend, monkeypatch):
    template = ThinkingTemplate()
    handler = object.__new__(handler_cls)
    handler.backend = backend
    handler.device = "cpu"
    handler.tokenizer = handler.processor = template
    handler.model = SimpleNamespace(generate=lambda input_ids, **_: input_ids)
    handler.pipe = lambda prompt, **_: [{"generated_text": "{}"}]
    handler.gen_kwargs = {}
    handler._generation_lock = Lock()
    monkeypatch.setattr(language_model, "mlx_generate", lambda *a, **k: "{}", raising=False)
    monkeypatch.setattr(language_model, "mlx_vlm_stream_generate", lambda *a, **k: iter(["{}"]), raising=False)

    handler._build_compaction_generate_fn()("system", "user")

    assert template.prompts[-1].endswith("<think></think>")

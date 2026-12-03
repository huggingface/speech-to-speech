import logging
from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option

logger = logging.getLogger(__name__)


@dataclass
class LanguageModelBaseArguments:
    model_name: str = option("Qwen/Qwen3.5-4B", "The pretrained language model to use.")
    user_role: str = option("user", "Role assigned to the user in the chat context. Default is 'user'.")
    init_chat_role: Optional[str] = option(
        None, "Deprecated and ignored: the initial chat context always uses the system role."
    )
    init_chat_prompt: str = option(
        "You are a helpful and friendly AI assistant. You are polite, respectful, and aim to provide concise responses of less than 20 words.",
        "The initial chat prompt to establish context for the language model.",
    )
    chat_size: int = option(30, "Number of interactions assistant-user to keep for the chat.")
    stream_batch_sentences: int = option(
        3,
        "Number of sentences to accumulate before yielding a batch during streaming. "
        "Set to 1 for sentence-by-sentence streaming. Default is 3.",
    )
    enable_lang_prompt: bool = option(
        False,
        "When True, add a language instruction to the system prompt for the current turn "
        "(e.g. 'Please reply to my message in French.'). Default is False.",
    )
    llm_current_date: bool = option(
        False,
        "Prepend today's date to the system prompt ('Today is Weekday, Month D, YYYY.'). Helps time-sensitive answers.",
    )
    llm_timezone: Optional[str] = option(None, "IANA timezone for --llm_current_date (default: server local time).")
    compact_history: bool = option(
        True,
        "When True, summarize older turns in the background once the chat exceeds chat_size, "
        "instead of synchronously evicting them. Adds an extra LLM call per compaction. Default is True.",
    )

    def __post_init__(self) -> None:
        if self.init_chat_role is not None:
            logger.warning("--init_chat_role is deprecated and ignored; the initial chat context uses the system role.")

"""Single ChatOpenAI factory — every agent uses gpt-5.4-nano, no exceptions."""

import warnings
from functools import lru_cache

from langchain_openai import ChatOpenAI

from hybrid.config import MODEL

# The Responses-API structured-output path emits noisy but harmless
# PydanticSerializationUnexpectedValue warnings while serializing tool/parsed
# unions; silence just those so logs stay readable.
warnings.filterwarnings("ignore", message=".*PydanticSerializationUnexpectedValue.*")
warnings.filterwarnings("ignore", message=".*serialized value may not be as expected.*")
warnings.filterwarnings("ignore", message=".*Pydantic serializer warnings.*")


@lru_cache(maxsize=8)
def get_llm(effort: str = "low", stream: bool = False) -> ChatOpenAI:
    """One cached client per (reasoning-effort, stream) pair.

    Routes through the Responses API (`use_responses_api=True`): gpt-5.4-nano
    rejects function tools + reasoning_effort on /v1/chat/completions, and the
    Memory Agent binds tools, so the whole system uses /v1/responses uniformly.

    `stream=False` (default) sets disable_streaming so INTERNAL reasoning /
    structured-output / tool-calling calls do NOT emit token events — otherwise
    the LangGraph "messages" stream would leak raw structured-output JSON and
    tool chatter into the chat UI. Only the final user-facing answer is built
    with stream=True so it streams token-by-token to assistant-ui.
    """
    return ChatOpenAI(
        model=MODEL, reasoning_effort=effort, timeout=120, max_retries=4,
        use_responses_api=True, disable_streaming=not stream,
    )

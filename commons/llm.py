import os

from dotenv import load_dotenv
from langchain_litellm import ChatLiteLLM

from commons.constants import ANTHROPIC_SONNET, OPENAI_GPT

load_dotenv()

ACTIVE_MODEL = OPENAI_GPT  # or ANTHROPIC_SONNET


def get_llm() -> ChatLiteLLM:
    """Chat model for the active provider; LiteLLM keeps the rest of the code provider-agnostic."""
    key_name = "ANTHROPIC_API_KEY" if ACTIVE_MODEL == ANTHROPIC_SONNET else "OPENAI_API_KEY"
    api_key = os.getenv(key_name)
    if not api_key:
        raise RuntimeError(f"{key_name} is not set. Add it to your .env file.")
    return ChatLiteLLM(model=ACTIVE_MODEL, api_key=api_key)

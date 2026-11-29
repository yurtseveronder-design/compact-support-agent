"""compact-support-agent: a small, robust, tool-using customer-support agent."""

__version__ = "0.1.0"

from .agent import Session, SessionStore, SupportAgent
from .llm import LLM, AnthropicLLM, LLMError, OpenAICompatibleLLM
from .offline import OfflineBrain
from .redact import redact
from .store import StoreBackend
from .tools import Tool, ToolRegistry
from .types import LLMReply, Message, Reply, ToolCall

__all__ = [
    "LLM",
    "AnthropicLLM",
    "LLMError",
    "LLMReply",
    "Message",
    "OfflineBrain",
    "OpenAICompatibleLLM",
    "Reply",
    "Session",
    "SessionStore",
    "StoreBackend",
    "SupportAgent",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "__version__",
    "redact",
]

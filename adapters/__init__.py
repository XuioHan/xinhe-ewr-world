"""Model adapter abstraction, disk response cache, mock, manual bridge, and OpenAI-compatible relay."""

from adapters.base import (
    AdapterResponse,
    BudgetExceededError,
    ModelProviderAdapter,
    extract_message_text,
)
from adapters.cache import ResponseCache
from adapters.json_utils import extract_json_text
from adapters.manual_bridge_adapter import ManualBridgeAdapter
from adapters.mock_adapter import FixtureMockAdapter
from adapters.openai_adapter import (
    MODEL_PRICING_PER_1M,
    OpenAICompatibleAdapter,
    resolve_model_pricing,
)
from adapters.reuse import HttpJournal, PendingCallError, PrefixReuseAdapter

__all__ = [
    "AdapterResponse",
    "BudgetExceededError",
    "FixtureMockAdapter",
    "HttpJournal",
    "MODEL_PRICING_PER_1M",
    "ManualBridgeAdapter",
    "ModelProviderAdapter",
    "OpenAICompatibleAdapter",
    "PendingCallError",
    "PrefixReuseAdapter",
    "ResponseCache",
    "extract_json_text",
    "extract_message_text",
    "resolve_model_pricing",
]

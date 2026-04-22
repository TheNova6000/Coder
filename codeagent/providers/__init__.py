"""
Provider abstraction layer for the Coding Agent.

Supports multiple LLM backends:
  - Ollama (local, no API key)
  - OpenAI-compatible (OpenRouter, Groq, Together, Mistral, HuggingFace, OpenAI)
  - Google Gemini (unique API format)
"""

from codeagent.providers.base import BaseProvider
from codeagent.providers.ollama import OllamaProvider
from codeagent.providers.openai_compat import OpenAICompatibleProvider
from codeagent.providers.gemini import GeminiProvider
from codeagent.providers.config import ProviderConfig, get_provider

__all__ = [
    "BaseProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "GeminiProvider",
    "ProviderConfig",
    "get_provider",
]

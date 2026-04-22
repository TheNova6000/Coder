"""
Base provider interface.

All LLM providers must implement this abstract class.
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseProvider(ABC):
    """Abstract base class for all LLM providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name (e.g. 'Ollama', 'OpenRouter')."""
        ...

    @property
    @abstractmethod
    def requires_api_key(self) -> bool:
        """Whether this provider needs an API key."""
        ...

    @abstractmethod
    def check_connection(self) -> tuple[bool, list[str] | str]:
        """
        Verify the provider is reachable and return available models.

        Returns:
            (True, [model_names])  on success
            (False, error_message) on failure
        """
        ...

    @abstractmethod
    def stream_chat(
        self,
        messages: list[dict],
        model: str,
        tools: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 8192,
        **kwargs,
    ) -> tuple[str, list[dict]]:
        """
        Send a chat request and stream the response.

        Args:
            messages:    Conversation history in OpenAI format
                         [{"role": "system"|"user"|"assistant"|"tool", "content": "..."}]
            model:       Model identifier string
            tools:       Tool/function definitions in OpenAI format
            temperature: Sampling temperature
            max_tokens:  Max output tokens

        Returns:
            (full_text, tool_calls)
            where tool_calls = [{"tool": "name", "input": {args}}]
        """
        ...

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} ({self.name})>"

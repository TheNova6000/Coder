"""
Provider configuration system.

Manages API keys and provider settings via:
  1. ~/.coder/config.json  (persistent config file)
  2. Environment variables  (fallback / override)
  3. CLI flags              (one-off override)

Config file structure:
{
    "default_provider": "ollama",
    "default_model": "qwen3.5:9b",
    "providers": {
        "ollama":      {"base_url": "http://localhost:11434"},
        "openrouter":  {"api_key": "sk-or-..."},
        "gemini":      {"api_key": "AIza..."},
        "groq":        {"api_key": "gsk_..."},
        "together":    {"api_key": "..."},
        "huggingface": {"api_key": "hf_..."},
        "openai":      {"api_key": "sk-..."},
        "mistral":     {"api_key": "..."}
    }
}
"""

import json
import os
from pathlib import Path
from typing import Optional

from codeagent.providers.base import BaseProvider


# ── Config file location ──────────────────────────────────────────

CONFIG_DIR = Path.home() / ".coder"
CONFIG_FILE = CONFIG_DIR / "config.json"


# ── Environment variable names ────────────────────────────────────

ENV_KEYS = {
    "openrouter":  "OPENROUTER_API_KEY",
    "gemini":      "GEMINI_API_KEY",
    "groq":        "GROQ_API_KEY",
    "together":    "TOGETHER_API_KEY",
    "huggingface": "HF_API_KEY",
    "openai":      "OPENAI_API_KEY",
    "mistral":     "MISTRAL_API_KEY",
}

# ── Default models per provider ───────────────────────────────────

DEFAULT_MODELS = {
    "ollama":      "qwen3.5:9b",
    "openrouter":  "meta-llama/llama-3.1-70b-instruct",
    "gemini":      "gemini-2.5-flash",
    "groq":        "llama-3.3-70b-versatile",
    "together":    "meta-llama/Llama-3.1-70B-Instruct-Turbo",
    "huggingface": "meta-llama/Llama-3.1-70B-Instruct",
    "openai":      "gpt-4o",
    "mistral":     "mistral-large-latest",
}


class ProviderConfig:
    """
    Loads, saves, and manages provider configuration.
    """

    def __init__(self):
        self._data = self._load()

    def _load(self) -> dict:
        """Load config from file, or return defaults."""
        if CONFIG_FILE.exists():
            try:
                return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            except Exception:
                pass

        return {
            "default_provider": "ollama",
            "default_model": "qwen3.5:9b",
            "providers": {
                "ollama": {"base_url": "http://localhost:11434"},
            },
        }

    def save(self):
        """Persist config to ~/.coder/config.json."""
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(
            json.dumps(self._data, indent=2),
            encoding="utf-8",
        )

    @property
    def default_provider(self) -> str:
        return self._data.get("default_provider", "ollama")

    @default_provider.setter
    def default_provider(self, value: str):
        self._data["default_provider"] = value
        self.save()

    @property
    def default_model(self) -> str:
        return self._data.get("default_model", "qwen3.5:9b")

    @default_model.setter
    def default_model(self, value: str):
        self._data["default_model"] = value
        self.save()

    def get_api_key(self, provider_id: str) -> Optional[str]:
        """
        Get API key for a provider. Priority:
          1. Environment variable
          2. Config file
        """
        # Check env var first
        env_name = ENV_KEYS.get(provider_id)
        if env_name:
            env_val = os.environ.get(env_name)
            if env_val:
                return env_val

        # Check config file
        provider_cfg = self._data.get("providers", {}).get(provider_id, {})
        return provider_cfg.get("api_key")

    def set_api_key(self, provider_id: str, api_key: str):
        """Store an API key in the config file."""
        if "providers" not in self._data:
            self._data["providers"] = {}
        if provider_id not in self._data["providers"]:
            self._data["providers"][provider_id] = {}
        self._data["providers"][provider_id]["api_key"] = api_key
        self.save()

    def get_base_url(self, provider_id: str) -> Optional[str]:
        """Get custom base URL for a provider (mainly for Ollama)."""
        provider_cfg = self._data.get("providers", {}).get(provider_id, {})
        return provider_cfg.get("base_url")

    def get_default_model(self, provider_id: str) -> str:
        """Get the default model for a specific provider."""
        return DEFAULT_MODELS.get(provider_id, "")

    def list_configured_providers(self) -> list[dict]:
        """List all providers that have API keys configured."""
        result = []

        # Ollama is always available (no key needed)
        result.append({
            "id": "ollama",
            "name": "Ollama (local)",
            "configured": True,
            "source": "no key needed",
        })

        for provider_id, env_name in ENV_KEYS.items():
            key = self.get_api_key(provider_id)
            source = "not configured"
            if key:
                env_val = os.environ.get(env_name)
                if env_val:
                    source = f"env ({env_name})"
                else:
                    source = "config file"

            from codeagent.providers.openai_compat import KNOWN_SERVICES
            name = KNOWN_SERVICES.get(provider_id, {}).get("name", provider_id)
            if provider_id == "gemini":
                name = "Google Gemini"

            result.append({
                "id": provider_id,
                "name": name,
                "configured": bool(key),
                "source": source,
            })

        return result


def get_provider(
    provider_id: str,
    api_key: Optional[str] = None,
    config: Optional[ProviderConfig] = None,
) -> BaseProvider:
    """
    Factory function — create a provider instance by ID.

    Args:
        provider_id: One of 'ollama', 'openrouter', 'gemini', 'groq',
                     'together', 'huggingface', 'openai', 'mistral'
        api_key:     Override API key (optional, for --api-key flag)
        config:      ProviderConfig instance (optional, will create one if needed)

    Returns:
        A BaseProvider instance ready to use.

    Raises:
        ValueError: If provider_id is unknown or API key is missing.
    """
    if config is None:
        config = ProviderConfig()

    provider_id = provider_id.lower().strip()

    # ── Ollama (local) ──
    if provider_id == "ollama":
        from codeagent.providers.ollama import OllamaProvider
        base_url = config.get_base_url("ollama") or "http://localhost:11434"
        return OllamaProvider(base_url=base_url)

    # ── Google Gemini (unique API) ──
    if provider_id == "gemini":
        from codeagent.providers.gemini import GeminiProvider
        key = api_key or config.get_api_key("gemini")
        if not key:
            raise ValueError(
                "No API key for Google Gemini.\n"
                "Set it with: coder --provider gemini --api-key YOUR_KEY\n"
                "Or set env var: GEMINI_API_KEY=YOUR_KEY\n"
                "Or run: /config gemini YOUR_KEY"
            )
        return GeminiProvider(api_key=key)

    # ── OpenAI-compatible services ──
    from codeagent.providers.openai_compat import KNOWN_SERVICES, OpenAICompatibleProvider

    if provider_id in KNOWN_SERVICES:
        key = api_key or config.get_api_key(provider_id)
        if not key:
            env_name = ENV_KEYS.get(provider_id, "???")
            svc_name = KNOWN_SERVICES[provider_id]["name"]
            raise ValueError(
                f"No API key for {svc_name}.\n"
                f"Set it with: coder --provider {provider_id} --api-key YOUR_KEY\n"
                f"Or set env var: {env_name}=YOUR_KEY\n"
                f"Or run: /config {provider_id} YOUR_KEY"
            )
        return OpenAICompatibleProvider.from_service(provider_id, key)

    # ── Unknown provider ──
    all_ids = ["ollama", "gemini"] + list(KNOWN_SERVICES.keys())
    raise ValueError(
        f"Unknown provider '{provider_id}'.\n"
        f"Available: {', '.join(all_ids)}"
    )

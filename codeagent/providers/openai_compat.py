"""
OpenAI-compatible provider — works with any service that implements
the OpenAI /v1/chat/completions API format.

Supported services (pre-configured):
  - OpenRouter   (openrouter.ai)
  - Groq         (groq.com)
  - Together AI  (together.ai)
  - Mistral      (mistral.ai)
  - Hugging Face (huggingface.co)
  - OpenAI       (openai.com)
  - Any custom OpenAI-compatible endpoint
"""

import json
import requests

from codeagent.providers.base import BaseProvider


# ── Pre-configured service endpoints ─────────────────────────────

KNOWN_SERVICES = {
    "openrouter": {
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "env_key": "OPENROUTER_API_KEY",
        "default_model": "meta-llama/llama-3.1-70b-instruct",
        "models_endpoint": True,
    },
    "groq": {
        "name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile",
        "models_endpoint": True,
    },
    "together": {
        "name": "Together AI",
        "base_url": "https://api.together.xyz/v1",
        "env_key": "TOGETHER_API_KEY",
        "default_model": "meta-llama/Llama-3.1-70B-Instruct-Turbo",
        "models_endpoint": True,
    },
    "mistral": {
        "name": "Mistral",
        "base_url": "https://api.mistral.ai/v1",
        "env_key": "MISTRAL_API_KEY",
        "default_model": "mistral-large-latest",
        "models_endpoint": True,
    },
    "huggingface": {
        "name": "Hugging Face",
        "base_url": "https://api-inference.huggingface.co/v1",
        "env_key": "HF_API_KEY",
        "default_model": "meta-llama/Llama-3.1-70B-Instruct",
        "models_endpoint": False,
    },
    "openai": {
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "default_model": "gpt-4o",
        "models_endpoint": True,
    },
}


class OpenAICompatibleProvider(BaseProvider):
    """
    Provider for any OpenAI-compatible chat completions API.

    Works with OpenRouter, Groq, Together AI, Mistral, Hugging Face, OpenAI,
    and any custom endpoint that follows the OpenAI API format.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        provider_name: str = "OpenAI-Compatible",
        has_models_endpoint: bool = True,
        extra_headers: dict | None = None,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._provider_name = provider_name
        self._has_models_endpoint = has_models_endpoint
        self._extra_headers = extra_headers or {}

    @classmethod
    def from_service(cls, service_id: str, api_key: str) -> "OpenAICompatibleProvider":
        """Create a provider from a known service ID (e.g. 'openrouter', 'groq')."""
        if service_id not in KNOWN_SERVICES:
            raise ValueError(
                f"Unknown service '{service_id}'. "
                f"Known: {', '.join(KNOWN_SERVICES.keys())}"
            )
        svc = KNOWN_SERVICES[service_id]
        return cls(
            api_key=api_key,
            base_url=svc["base_url"],
            provider_name=svc["name"],
            has_models_endpoint=svc.get("models_endpoint", True),
        )

    @property
    def name(self) -> str:
        return self._provider_name

    @property
    def requires_api_key(self) -> bool:
        return True

    def _headers(self) -> dict:
        h = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        h.update(self._extra_headers)
        return h

    def check_connection(self) -> tuple[bool, list[str] | str]:
        if not self._api_key:
            return False, f"No API key configured for {self._provider_name}."

        if not self._has_models_endpoint:
            # Some providers (e.g. HuggingFace) don't have a /models endpoint
            return True, [f"(model listing not supported by {self._provider_name})"]

        try:
            r = requests.get(
                f"{self._base_url}/models",
                headers=self._headers(),
                timeout=15,
            )
            r.raise_for_status()
            data = r.json()

            # OpenAI format: {"data": [{"id": "model-name"}, ...]}
            if isinstance(data, dict) and "data" in data:
                models = [m.get("id", "?") for m in data["data"][:50]]
            elif isinstance(data, list):
                models = [m.get("id", m.get("name", "?")) for m in data[:50]]
            else:
                models = ["(could not parse model list)"]

            return True, models

        except requests.ConnectionError:
            return False, f"Cannot connect to {self._provider_name} at {self._base_url}"
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 401:
                return False, f"Invalid API key for {self._provider_name}."
            return False, f"{self._provider_name} error: {e}"
        except Exception as e:
            return False, f"{self._provider_name} error: {e}"

    def stream_chat(
        self,
        messages: list[dict],
        model: str,
        tools: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 8192,
        console=None,
        debug: bool = False,
        **kwargs,
    ) -> tuple[str, list[dict]]:
        """
        Stream a chat completion from an OpenAI-compatible API.

        The tool calling format is identical to OpenAI's:
        - Tools passed as `tools` parameter
        - Tool calls returned in `choices[0].delta.tool_calls`
        """
        payload = {
            "model": model,
            "messages": self._prepare_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        # Only include tools if we have them
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        try:
            resp = requests.post(
                f"{self._base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
                stream=True,
                timeout=None,
            )
            resp.raise_for_status()
        except requests.ConnectionError:
            if console:
                console.print(f"[red]✗ Lost connection to {self._provider_name}.[/red]")
            return "", []
        except requests.HTTPError as e:
            error_body = ""
            if e.response is not None:
                try:
                    error_body = e.response.json().get("error", {}).get("message", e.response.text[:200])
                except Exception:
                    error_body = e.response.text[:200]
            if console:
                console.print(f"[red]✗ {self._provider_name} error: {error_body or e}[/red]")
            return "", []
        except Exception as e:
            if console:
                console.print(f"[red]✗ {self._provider_name} error: {e}[/red]")
            return "", []

        full_text = ""
        tool_calls_map: dict[int, dict] = {}  # index → {name, arguments_str}
        suppress = False
        buf = ""

        if console:
            console.print()

        for line in resp.iter_lines():
            if not line:
                continue

            line_str = line.decode("utf-8", errors="replace").strip()

            # SSE format: "data: {...}" or "data: [DONE]"
            if line_str.startswith("data: "):
                line_str = line_str[6:]
            elif not line_str.startswith("{"):
                continue

            if line_str == "[DONE]":
                break

            try:
                chunk = json.loads(line_str)
            except json.JSONDecodeError:
                continue

            choices = chunk.get("choices", [])
            if not choices:
                continue

            delta = choices[0].get("delta", {})
            finish_reason = choices[0].get("finish_reason")

            # ── Collect streamed text ──
            token = delta.get("content", "") or ""
            if token:
                full_text += token
                for char in token:
                    buf += char
                    if suppress:
                        if buf.endswith("</think>"):
                            suppress = False
                            buf = ""
                    else:
                        if buf.endswith("<think>"):
                            flush = buf[:-7]
                            if flush:
                                print(flush, end="", flush=True)
                            buf = ""
                            suppress = True
                        elif len(buf) > 8:
                            safe = buf[:-8]
                            buf = buf[-8:]
                            print(safe, end="", flush=True)

            # ── Collect streamed tool calls ──
            if delta.get("tool_calls"):
                for tc_delta in delta["tool_calls"]:
                    idx = tc_delta.get("index", 0)
                    if idx not in tool_calls_map:
                        tool_calls_map[idx] = {"name": "", "arguments_str": ""}

                    fn = tc_delta.get("function", {})
                    if fn.get("name"):
                        tool_calls_map[idx]["name"] = fn["name"]
                    if fn.get("arguments"):
                        tool_calls_map[idx]["arguments_str"] += fn["arguments"]

            if finish_reason:
                if not suppress and buf and "<think>" not in buf:
                    print(buf, end="", flush=True)
                break

        print()

        # ── Parse collected tool calls ──
        tool_calls = []
        for idx in sorted(tool_calls_map.keys()):
            tc = tool_calls_map[idx]
            if tc["name"]:
                try:
                    args = json.loads(tc["arguments_str"]) if tc["arguments_str"] else {}
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append({"tool": tc["name"], "input": args})

        if debug and console:
            console.print(f"\n[dim]  [debug] {len(full_text)} chars, {len(tool_calls)} tool calls[/dim]")
            for tc in tool_calls:
                console.print(f"[dim]  [debug]   → {tc['tool']}({list(tc['input'].keys())})[/dim]")

        return full_text, tool_calls

    def _prepare_messages(self, messages: list[dict]) -> list[dict]:
        """
        Convert internal message format to OpenAI API format.
        Mainly handles 'tool' role messages which need a tool_call_id.
        """
        prepared = []
        pending_tool_call_ids = []

        for msg in messages:
            role = msg.get("role", "user")

            if role == "assistant" and msg.get("tool_calls"):
                # Format assistant tool_call messages for OpenAI API
                tc_list = []
                for i, tc in enumerate(msg["tool_calls"]):
                    fn = tc.get("function", {})
                    call_id = f"call_{id(msg)}_{i}"
                    pending_tool_call_ids.append(call_id)
                    tc_list.append({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": json.dumps(fn.get("arguments", {})),
                        },
                    })
                prepared.append({
                    "role": "assistant",
                    "content": msg.get("content", "") or None,
                    "tool_calls": tc_list,
                })

            elif role == "tool":
                # Tool result messages need a tool_call_id
                call_id = pending_tool_call_ids.pop(0) if pending_tool_call_ids else f"call_unknown"
                prepared.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": msg.get("content", ""),
                })

            else:
                prepared.append({
                    "role": role,
                    "content": msg.get("content", ""),
                })

        return prepared

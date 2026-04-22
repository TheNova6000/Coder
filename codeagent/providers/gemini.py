"""
Google Gemini provider — uses the generateContent / streamGenerateContent API.

Google's API format is different from OpenAI's:
  - Messages use "contents" with "parts" instead of "messages"
  - Tools use "function_declarations" instead of "functions"
  - Tool calls come as "functionCall" parts
  - Tool results are sent as "functionResponse" parts
  - Auth via ?key= query parameter (not Bearer token)

This provider translates between our internal OpenAI-style format
and Gemini's native format transparently.
"""

import json
import requests

from codeagent.providers.base import BaseProvider


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

# Default models available
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
]


class GeminiProvider(BaseProvider):
    """Google Gemini API provider with function calling support."""

    def __init__(self, api_key: str, base_url: str | None = None):
        self._api_key = api_key
        self._base_url = (base_url or GEMINI_BASE_URL).rstrip("/")

    @property
    def name(self) -> str:
        return "Google Gemini"

    @property
    def requires_api_key(self) -> bool:
        return True

    def check_connection(self) -> tuple[bool, list[str] | str]:
        if not self._api_key:
            return False, "No API key configured for Google Gemini."

        try:
            r = requests.get(
                f"{self._base_url}/models?key={self._api_key}",
                timeout=15,
            )
            r.raise_for_status()
            data = r.json()
            models = []
            for m in data.get("models", []):
                name = m.get("name", "")
                # Strip "models/" prefix
                if name.startswith("models/"):
                    name = name[7:]
                if "generateContent" in str(m.get("supportedGenerationMethods", [])):
                    models.append(name)
            return True, models[:30]

        except requests.ConnectionError:
            return False, "Cannot connect to Google Gemini API."
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 400:
                return False, "Invalid API key for Google Gemini."
            return False, f"Gemini API error: {e}"
        except Exception as e:
            return False, f"Gemini error: {e}"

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
        # Convert OpenAI format → Gemini format
        contents = self._convert_messages(messages)
        gemini_tools = self._convert_tools(tools)

        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }

        if gemini_tools:
            payload["tools"] = gemini_tools

        url = f"{self._base_url}/models/{model}:streamGenerateContent?key={self._api_key}&alt=sse"

        try:
            resp = requests.post(url, json=payload, stream=True, timeout=None)
            resp.raise_for_status()
        except requests.ConnectionError:
            if console:
                console.print("[red]✗ Lost connection to Gemini API.[/red]")
            return "", []
        except requests.HTTPError as e:
            error_body = ""
            if e.response is not None:
                try:
                    err_json = e.response.json()
                    error_body = err_json.get("error", {}).get("message", e.response.text[:300])
                except Exception:
                    error_body = e.response.text[:300]
            if console:
                console.print(f"[red]✗ Gemini error: {error_body or e}[/red]")
            return "", []
        except Exception as e:
            if console:
                console.print(f"[red]✗ Gemini error: {e}[/red]")
            return "", []

        full_text = ""
        tool_calls = []
        suppress = False
        buf = ""

        if console:
            console.print()

        for line in resp.iter_lines():
            if not line:
                continue

            line_str = line.decode("utf-8", errors="replace").strip()

            # SSE format
            if line_str.startswith("data: "):
                line_str = line_str[6:]
            elif not line_str.startswith("{"):
                continue

            try:
                chunk = json.loads(line_str)
            except json.JSONDecodeError:
                continue

            candidates = chunk.get("candidates", [])
            if not candidates:
                continue

            content = candidates[0].get("content", {})
            parts = content.get("parts", [])

            for part in parts:
                # ── Text parts ──
                if "text" in part:
                    token = part["text"]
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

                # ── Function call parts ──
                if "functionCall" in part:
                    fc = part["functionCall"]
                    tool_calls.append({
                        "tool": fc.get("name", ""),
                        "input": fc.get("args", {}),
                    })

        # Flush remaining text buffer
        if not suppress and buf and "<think>" not in buf:
            print(buf, end="", flush=True)
        print()

        if debug and console:
            console.print(f"\n[dim]  [debug] {len(full_text)} chars, {len(tool_calls)} tool calls[/dim]")
            for tc in tool_calls:
                console.print(f"[dim]  [debug]   → {tc['tool']}({list(tc['input'].keys())})[/dim]")

        return full_text, tool_calls

    # ── Format Converters ─────────────────────────────────────────

    def _convert_messages(self, messages: list[dict]) -> list[dict]:
        """Convert OpenAI-style messages to Gemini contents format."""
        contents = []

        for msg in messages:
            role = msg.get("role", "user")

            # Skip system messages — they go in systemInstruction (handled separately)
            if role == "system":
                continue

            if role == "assistant":
                parts = []
                text = msg.get("content", "")
                if text:
                    parts.append({"text": text})

                # Convert tool calls to functionCall parts
                if msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        fn = tc.get("function", {})
                        parts.append({
                            "functionCall": {
                                "name": fn.get("name", ""),
                                "args": fn.get("arguments", {}),
                            }
                        })

                if parts:
                    contents.append({"role": "model", "parts": parts})

            elif role == "tool":
                # Tool results become functionResponse parts
                try:
                    result = json.loads(msg.get("content", "{}"))
                except (json.JSONDecodeError, TypeError):
                    result = {"result": msg.get("content", "")}

                # Find the tool name from the preceding assistant message
                tool_name = self._find_tool_name_for_result(messages, msg)

                contents.append({
                    "role": "function",
                    "parts": [{
                        "functionResponse": {
                            "name": tool_name,
                            "response": result,
                        }
                    }]
                })

            else:
                # user messages
                contents.append({
                    "role": "user",
                    "parts": [{"text": msg.get("content", "")}],
                })

        return contents

    def _find_tool_name_for_result(self, messages: list[dict], tool_msg: dict) -> str:
        """Find the tool name by looking at the preceding assistant message's tool_calls."""
        # Count tool messages before this one to find the right index
        tool_count = 0
        for msg in messages:
            if msg is tool_msg:
                break
            if msg["role"] == "tool":
                tool_count += 1

        # Walk backward to find the assistant message with tool_calls
        assistant_tc_index = 0
        for msg in messages:
            if msg is tool_msg:
                break
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                assistant_tc_index = 0
                for tc in msg["tool_calls"]:
                    assistant_tc_index += 1

        return "unknown_tool"

    def _convert_tools(self, tools: list[dict]) -> list[dict]:
        """Convert OpenAI tool format to Gemini function_declarations format."""
        if not tools:
            return []

        declarations = []
        for tool in tools:
            if tool.get("type") != "function":
                continue
            fn = tool.get("function", {})
            decl = {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
            }
            params = fn.get("parameters", {})
            if params:
                # Convert OpenAI JSON Schema types to Gemini types
                decl["parameters"] = self._convert_schema(params)
            declarations.append(decl)

        return [{"function_declarations": declarations}] if declarations else []

    def _convert_schema(self, schema: dict) -> dict:
        """Convert OpenAI JSON Schema to Gemini schema format (uppercase types)."""
        result = {}

        if "type" in schema:
            result["type"] = schema["type"].upper()
        if "description" in schema:
            result["description"] = schema["description"]
        if "enum" in schema:
            result["enum"] = schema["enum"]
        if "required" in schema:
            result["required"] = schema["required"]

        if "properties" in schema:
            result["properties"] = {}
            for key, val in schema["properties"].items():
                result["properties"][key] = self._convert_schema(val)

        if "items" in schema:
            result["items"] = self._convert_schema(schema["items"])

        return result

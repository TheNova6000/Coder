"""
Ollama provider — local LLM inference via Ollama's /api/chat endpoint.

This is the default provider. No API key required.
Requires Ollama running locally (ollama serve).
"""

import json
import requests

from codeagent.providers.base import BaseProvider


class OllamaProvider(BaseProvider):
    """Local LLM provider using Ollama."""

    def __init__(self, base_url: str = "http://localhost:11434"):
        self._base_url = base_url.rstrip("/")

    @property
    def name(self) -> str:
        return "Ollama"

    @property
    def requires_api_key(self) -> bool:
        return False

    def check_connection(self) -> tuple[bool, list[str] | str]:
        try:
            r = requests.get(f"{self._base_url}/api/tags", timeout=15)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            return True, models
        except requests.ConnectionError:
            return False, "Cannot connect to Ollama — is it running? (ollama serve)"
        except Exception as e:
            return False, str(e)

    def stream_chat(
        self,
        messages: list[dict],
        model: str,
        tools: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 8192,
        top_p: float = 0.9,
        num_ctx: int = 65536,
        console=None,
        debug: bool = False,
        **kwargs,
    ) -> tuple[str, list[dict]]:
        payload = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": max_tokens,
                "top_p": top_p,
            },
        }

        try:
            resp = requests.post(
                f"{self._base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=None,
            )
            resp.raise_for_status()
        except requests.ConnectionError:
            if console:
                console.print("[red]✗ Lost connection to Ollama.[/red]")
            return "", []
        except Exception as e:
            if console:
                console.print(f"[red]✗ Ollama error: {e}[/red]")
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
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue

            msg = chunk.get("message", {})
            token = msg.get("content", "")

            # ── Collect tool calls ──
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    if name:
                        tool_calls.append({"tool": name, "input": args})

            # ── Stream text with <think> suppression ──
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

            if chunk.get("done", False):
                if not suppress and buf and "<think>" not in buf:
                    print(buf, end="", flush=True)
                break

        print()

        if debug and console:
            console.print(f"\n[dim]  [debug] {len(full_text)} chars, {len(tool_calls)} tool calls[/dim]")
            for tc in tool_calls:
                console.print(f"[dim]  [debug]   → {tc['tool']}({list(tc['input'].keys())})[/dim]")

        return full_text, tool_calls

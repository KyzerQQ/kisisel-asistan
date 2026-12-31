"""Model clients: Ollama for real use, and a scripted offline model for tests and demos."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .prompts import TOOL_RESULT_PREFIX, tool_call_text


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class Reply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ModelError(RuntimeError):
    pass


class ChatModel(Protocol):
    name: str

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply: ...


class OllamaChat:
    """Talks to ``POST /api/chat`` on a local Ollama server."""

    def __init__(self, base_url: str, model: str, temperature: float = 0.3, timeout: float = 120.0,
                 client: httpx.AsyncClient | None = None):
        self.base_url = base_url.rstrip("/")
        self.name = model
        self.temperature = temperature
        self.client = client or httpx.AsyncClient(timeout=timeout)

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        payload: dict = {"model": self.name, "messages": messages, "stream": False,
                         "options": {"temperature": self.temperature}}
        if tools:
            payload["tools"] = tools
        try:
            resp = await self.client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise ModelError(f"cannot reach Ollama at {self.base_url} ({exc.__class__.__name__}). Is it running?") from exc
        if resp.status_code == 404:
            raise ModelError(f"Ollama has no model {self.name!r}. Run: ollama pull {self.name}")
        if resp.status_code >= 400:
            raise ModelError(f"Ollama error {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        msg = data.get("message") or {}
        calls = []
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if fn.get("name"):
                calls.append(ToolCall(fn["name"], args if isinstance(args, dict) else {}))
        return Reply(str(msg.get("content") or ""), calls, int(data.get("prompt_eval_count") or 0),
                     int(data.get("eval_count") or 0))

    async def health(self) -> dict:
        try:
            resp = await self.client.get(f"{self.base_url}/api/tags", timeout=5)
            names = [m.get("name", "") for m in resp.json().get("models", [])]
        except (httpx.HTTPError, ValueError):
            return {"ollama": "unreachable", "model": self.name, "model_installed": False}
        installed = any(n == self.name or n == f"{self.name}:latest" for n in names)
        return {"ollama": "ok", "model": self.name, "model_installed": installed}

    async def aclose(self) -> None:
        await self.client.aclose()


class ScriptedChat:
    """A tiny rule-based stand-in for a model. Lets you run the whole app with no GPU or Ollama.

    It understands a few Turkish/English phrasings for notes, reminders and document search and
    replies with the same JSON protocol the real model uses, so the agent loop is exercised for
    real. ``replies`` can pre-load exact answers for tests.
    """

    name = "scripted"

    def __init__(self, replies: list[str] | None = None):
        self.replies = list(replies or [])
        self.calls: list[list[dict]] = []

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        self.calls.append(list(messages))
        if self.replies:
            return Reply(self.replies.pop(0))
        last = messages[-1]["content"]
        if last.startswith(TOOL_RESULT_PREFIX):
            return Reply(self._after_tool(last, messages))
        return Reply(self._first(last))

    @staticmethod
    def _is_turkish(text: str) -> bool:
        return bool(re.search(r"[çğıöşüİ]|\b(?:ve|bir|bu|ne|mi|not|hatırlat|ara)\b", text, re.I))

    def _first(self, text: str) -> str:
        low = text.lower()
        m = re.search(r"(?:not al|note|şunu not et|write down)[:\s]+(.+)", text, re.I)
        if m:
            return tool_call_text("add_note", {"text": m.group(1).strip()})
        m = re.search(r"(?:hatırlat|remind me)[:\s]*(.*)", text, re.I)
        if m:
            when = re.search(r"(yarın|tomorrow|bugün|today)?\s*(\d{1,2}[:.]\d{2})|(\d+\s*(?:saat|dakika|hours?|minutes?)\s*(?:sonra)?)", text, re.I)
            phrase = (when.group(0).strip() if when else "yarın 09:00")
            body = re.sub(rf"{re.escape(phrase)}|hatırlat\w*|remind me|bana", "", text, flags=re.I).strip(" ,.:?") or text
            return tool_call_text("add_reminder", {"text": body, "when": phrase})
        if "notlar" in low or "my notes" in low:
            return tool_call_text("list_notes", {})
        if "hatırlatmalar" in low or "reminders" in low:
            return tool_call_text("list_reminders", {})
        m = re.search(r"(?:belgelerimde|dokümanlarımda|search my docs for|in my docs)\s+(.+?)(?:\s+ara)?\??$", text, re.I)
        if m:
            return tool_call_text("search_docs", {"query": m.group(1)})
        return "Merhaba! Not alabilir, hatırlatma kurabilir, belgelerinde arama yapabilirim." if self._is_turkish(text) \
            else "Hi! I can take notes, set reminders and search your documents."

    def _after_tool(self, result: str, messages: list[dict]) -> str:
        user_text = next((m["content"] for m in reversed(messages) if m["role"] == "user"
                          and not m["content"].startswith(TOOL_RESULT_PREFIX)), "")
        tr = self._is_turkish(user_text)
        body = result.split("\n", 1)[1] if "\n" in result else result
        if body.startswith("error"):
            return ("Bunu yapamadım: " if tr else "I could not do that: ") + body
        first = re.sub(r"</?data[^>]*>", "", body).strip().splitlines()
        snippet = first[0][:200] if first else ""
        return ("Tamam. " if tr else "Done. ") + snippet

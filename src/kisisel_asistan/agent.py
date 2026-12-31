"""The conversation loop: history + system prompt -> model -> tools -> model -> answer.

Memory has two layers:
* short-term: the last ``history_messages`` messages of the session go with every request;
* running summary: once a session grows past ``summarize_after`` messages, the older part is
  folded into a short summary by the model itself and stored, so long chats stay within the
  context window of a small model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from .config import Settings
from .llm import ChatModel, ModelError, Reply
from .prompts import parse_tool_call, system_prompt, tool_call_text, tool_result_text
from .store import Store
from .tools import ToolBox, ToolResult

SUMMARY_PROMPT = (
    "Summarize the conversation below in at most 6 short bullet points. Keep facts the user stated, "
    "decisions and open questions. Write in the language the user used. Only output the bullets.\n\n"
)


@dataclass
class Turn:
    session_id: str
    reply: str
    tools: list[ToolResult] = field(default_factory=list)
    model: str = ""
    seconds: float = 0.0

    def as_dict(self) -> dict:
        return {"session_id": self.session_id, "reply": self.reply, "model": self.model,
                "seconds": round(self.seconds, 2), "tools": [t.as_dict() for t in self.tools]}


class Assistant:
    def __init__(self, settings: Settings, model: ChatModel, store: Store, toolbox: ToolBox,
                 clock: Callable[[], datetime] = datetime.now):
        self.settings, self.model, self.store, self.toolbox, self.clock = settings, model, store, toolbox, clock

    @property
    def native(self) -> bool:
        return self.settings.tool_mode == "native"

    def _history(self, sid: str) -> tuple[str, list[dict]]:
        summary, upto = self.store.get_summary(sid)
        recent = self.store.messages(sid, after_id=upto, limit=self.settings.history_messages)
        return summary, [{"role": m.role, "content": m.content} for m in recent]

    async def ask(self, text: str, session_id: str | None = None) -> Turn:
        started = time.perf_counter()
        sid = session_id if session_id and self.store.session_exists(session_id) else self.store.create_session()
        self.store.set_title(sid, text.strip().splitlines()[0] if text.strip() else "")

        summary, history = self._history(sid)
        messages = [{"role": "system", "content": system_prompt(self.clock(), self.toolbox.catalog(), summary,
                                                                 native=self.native)}]
        messages += history + [{"role": "user", "content": text}]
        self.store.add_message(sid, "user", text)

        results: list[ToolResult] = []
        final = ""
        for _ in range(self.settings.max_tool_steps + 1):
            try:
                reply: Reply = await self.model.chat(messages, self.toolbox.specs() if self.native else None)
            except ModelError as exc:
                final = f"(model error) {exc}"
                break
            calls = [(c.name, c.args) for c in reply.tool_calls]
            if not calls and not self.native:
                parsed = parse_tool_call(reply.content)
                calls = [parsed] if parsed else []
            if not calls:
                final = reply.content.strip()
                break
            if len(results) >= self.settings.max_tool_steps:
                final = "I stopped after too many tool steps. Please rephrase or ask one thing at a time."
                break
            for name, args in calls:
                result = self.toolbox.run(name, args)
                results.append(result)
                if self.native:
                    messages.append({"role": "assistant", "content": "",
                                     "tool_calls": [{"function": {"name": name, "arguments": args}}]})
                    messages.append({"role": "tool", "content": result.output})
                else:
                    messages.append({"role": "assistant", "content": tool_call_text(name, args)})
                    messages.append({"role": "user", "content": tool_result_text(name, result.output)})

        if not final:
            final = "..."
        self.store.add_message(sid, "assistant", final, {"tools": [r.as_dict() for r in results]})
        await self._maybe_summarize(sid)
        return Turn(sid, final, results, self.model.name, time.perf_counter() - started)

    async def _maybe_summarize(self, sid: str) -> bool:
        summary, upto = self.store.get_summary(sid)
        if self.store.count_messages(sid, after_id=upto) <= self.settings.summarize_after:
            return False
        pending = self.store.messages(sid, after_id=upto)
        keep = self.settings.history_messages
        to_fold = pending[:-keep] if keep else pending
        if not to_fold:
            return False
        transcript = "\n".join(f"{m.role}: {m.content}" for m in to_fold)
        if summary:
            transcript = f"Previous summary:\n{summary}\n\n{transcript}"
        try:
            reply = await self.model.chat([{"role": "user", "content": SUMMARY_PROMPT + transcript}])
        except ModelError:
            return False
        self.store.set_summary(sid, reply.content.strip()[:2000], to_fold[-1].id)
        return True

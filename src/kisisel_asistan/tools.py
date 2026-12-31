"""The assistant's tools: notes, reminders and search over your documents.

Deliberately small and local. There is no shell, no file writing outside the database, no network
and no delete. Every tool validates its arguments with a pydantic model, and every result is plain
text the model can read. Errors come back as text too, so a bad call never crashes a conversation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from pydantic import BaseModel, Field, ValidationError

from .docsearch import DocIndex
from .guard import wrap_untrusted
from .store import Store
from .timeparse import TimeParseError, parse_when


class AddNote(BaseModel):
    text: str = Field(min_length=1, max_length=2000, description="What to write down")
    tags: str = Field(default="", max_length=200, description="Optional comma-separated tags")


class ListNotes(BaseModel):
    query: str | None = Field(default=None, max_length=200, description="Optional word to filter notes")
    limit: int = Field(default=10, ge=1, le=50)


class AddReminder(BaseModel):
    text: str = Field(min_length=1, max_length=500, description="What to remind about")
    when: str = Field(min_length=1, max_length=100,
                      description="Time phrase, e.g. 'yarın 10:00', 'tomorrow 09:00', 'in 2 hours', '2027-01-15 14:30'")


class ListReminders(BaseModel):
    include_done: bool = False


class CompleteReminder(BaseModel):
    id: int = Field(ge=1)


class SearchDocs(BaseModel):
    query: str = Field(min_length=1, max_length=300, description="Words to look for in the user's documents")
    k: int = Field(default=3, ge=1, le=8)


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[BaseModel], str]

    def json_schema(self) -> dict:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return schema

    def ollama_spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.json_schema()}}

    def signature(self) -> str:
        props = self.json_schema().get("properties", {})
        required = set(self.json_schema().get("required", []))
        args = ", ".join(f"{k}{'' if k in required else '?'}" for k in props)
        return f"{self.name}({args}): {self.description}"


@dataclass
class ToolResult:
    name: str
    args: dict
    ok: bool
    output: str

    def as_dict(self) -> dict:
        return {"name": self.name, "args": self.args, "ok": self.ok, "output": self.output}


class ToolBox:
    def __init__(self, store: Store, docs: DocIndex, clock: Callable[[], datetime] = datetime.now):
        self.store, self.docs, self.clock = store, docs, clock
        self.tools: dict[str, Tool] = {t.name: t for t in self._build()}

    def _build(self) -> list[Tool]:
        return [
            Tool("add_note", "Save a note for the user.", AddNote, self._add_note),
            Tool("list_notes", "List the user's saved notes, newest first.", ListNotes, self._list_notes),
            Tool("add_reminder", "Create a reminder at a time.", AddReminder, self._add_reminder),
            Tool("list_reminders", "List open reminders by due time.", ListReminders, self._list_reminders),
            Tool("complete_reminder", "Mark a reminder as done by its id.", CompleteReminder, self._complete),
            Tool("search_docs", "Search the user's own documents folder.", SearchDocs, self._search),
        ]

    # ---- dispatch ------------------------------------------------------------
    def run(self, name: str, args: dict | None) -> ToolResult:
        args = args if isinstance(args, dict) else {}
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult(name, args, False, f"error: unknown tool {name!r}. Available: {', '.join(self.tools)}")
        try:
            parsed = tool.args_model.model_validate(args)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'args'}: {e['msg']}" for e in exc.errors())
            return ToolResult(name, args, False, f"error: invalid arguments ({problems})")
        try:
            return ToolResult(name, parsed.model_dump(), True, tool.run(parsed))
        except (TimeParseError, ValueError) as exc:
            return ToolResult(name, parsed.model_dump(), False, f"error: {exc}")

    # ---- implementations -------------------------------------------------------
    def _add_note(self, a: AddNote) -> str:
        note_id = self.store.add_note(a.text.strip(), a.tags.strip())
        return f"saved note #{note_id}"

    def _list_notes(self, a: ListNotes) -> str:
        notes = self.store.list_notes(a.query, a.limit)
        if not notes:
            return "no notes found"
        lines = [f"#{n['id']} ({n['created_at'][:10]}) {n['text']}" + (f" [tags: {n['tags']}]" if n["tags"] else "")
                 for n in notes]
        return wrap_untrusted("notes", "\n".join(lines))

    def _add_reminder(self, a: AddReminder) -> str:
        now = self.clock()
        due = parse_when(a.when, now)
        if due < now:
            raise ValueError(f"that time ({due:%Y-%m-%d %H:%M}) is in the past")
        rid = self.store.add_reminder(a.text.strip(), due)
        return f"saved reminder #{rid} for {due:%Y-%m-%d %H:%M} ({due:%A})"

    def _list_reminders(self, a: ListReminders) -> str:
        items = self.store.list_reminders(include_done=a.include_done)
        if not items:
            return "no open reminders"
        now = self.clock().isoformat(timespec="minutes")
        lines = [f"#{r['id']} {r['due_at'].replace('T', ' ')} {r['text']}"
                 + (" (done)" if r["done"] else " (overdue)" if r["due_at"] < now else "") for r in items]
        return wrap_untrusted("reminders", "\n".join(lines))

    def _complete(self, a: CompleteReminder) -> str:
        if not self.store.complete_reminder(a.id):
            raise ValueError(f"no open reminder #{a.id}")
        return f"reminder #{a.id} marked done"

    def _search(self, a: SearchDocs) -> str:
        hits = self.docs.search(a.query, a.k)
        if not hits:
            return "no matching documents"
        return "\n".join(wrap_untrusted(f"{h.path}", h.text) for h in hits)

    # ---- prompt helpers ----------------------------------------------------------
    def specs(self) -> list[dict]:
        return [t.ollama_spec() for t in self.tools.values()]

    def catalog(self) -> str:
        return "\n".join(f"- {t.signature()}" for t in self.tools.values())


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)

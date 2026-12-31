"""Wiring and the HTTP API (FastAPI)."""

from __future__ import annotations

import hmac
from datetime import datetime, timedelta
from importlib import resources

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .agent import Assistant
from .config import Settings
from .docsearch import DocIndex
from .llm import ChatModel, OllamaChat, ScriptedChat
from .store import Store
from .tools import ToolBox


def build_assistant(settings: Settings, model: ChatModel | None = None, mock: bool = False) -> Assistant:
    settings.ensure_dirs()
    store = Store(settings.db_path)
    docs = DocIndex(settings.resolved_docs_dir)
    if model is None:
        model = ScriptedChat() if mock else OllamaChat(settings.ollama_url, settings.model, settings.temperature,
                                                       settings.request_timeout)
    return Assistant(settings, model, store, ToolBox(store, docs))


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str | None = Field(default=None, max_length=40)


def create_app(settings: Settings | None = None, model: ChatModel | None = None, mock: bool = False) -> FastAPI:
    settings = settings or Settings()
    assistant = build_assistant(settings, model, mock)
    app = FastAPI(title="kisisel-asistan", version="0.1.0")
    app.state.assistant = assistant

    def auth(authorization: str | None = Header(default=None)) -> None:
        if not settings.api_token:
            return
        expected = f"Bearer {settings.api_token}"
        if not authorization or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="missing or wrong token")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return resources.files("kisisel_asistan").joinpath("web/index.html").read_text(encoding="utf-8")

    @app.get("/healthz")
    async def healthz() -> dict:
        health = {"status": "ok", "tool_mode": settings.tool_mode}
        if isinstance(assistant.model, OllamaChat):
            health.update(await assistant.model.health())
        else:
            health["model"] = assistant.model.name
        return health

    @app.post("/api/chat", dependencies=[Depends(auth)])
    async def chat(body: ChatIn) -> dict:
        turn = await assistant.ask(body.message, body.session_id)
        return turn.as_dict()

    @app.get("/api/sessions", dependencies=[Depends(auth)])
    def sessions() -> list[dict]:
        return assistant.store.list_sessions()

    @app.get("/api/sessions/{sid}", dependencies=[Depends(auth)])
    def session_messages(sid: str) -> dict:
        if not assistant.store.session_exists(sid):
            raise HTTPException(status_code=404, detail="no such session")
        summary, _ = assistant.store.get_summary(sid)
        msgs = [{"role": m.role, "content": m.content, "meta": m.meta, "at": m.created_at}
                for m in assistant.store.messages(sid)]
        return {"id": sid, "summary": summary, "messages": msgs}

    @app.get("/api/notes", dependencies=[Depends(auth)])
    def notes(q: str | None = None) -> list[dict]:
        return assistant.store.list_notes(q, 100)

    @app.get("/api/reminders", dependencies=[Depends(auth)])
    def reminders(due_within_hours: float | None = None) -> list[dict]:
        before = datetime.now() + timedelta(hours=due_within_hours) if due_within_hours is not None else None
        return assistant.store.list_reminders(due_before=before)

    @app.post("/api/reminders/{rid}/done", dependencies=[Depends(auth)])
    def reminder_done(rid: int) -> dict:
        if not assistant.store.complete_reminder(rid):
            raise HTTPException(status_code=404, detail="no open reminder with that id")
        return {"ok": True}

    @app.post("/api/docs/reindex", dependencies=[Depends(auth)])
    def reindex() -> dict:
        return {"chunks": assistant.toolbox.docs.refresh(force=True), "folder": str(assistant.toolbox.docs.root)}

    return app

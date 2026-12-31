"""Command line: chat in the terminal, run the web UI, and manage notes, reminders and docs."""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timedelta

from .app import build_assistant, create_app
from .config import Settings


def _settings(args) -> Settings:
    overrides = {}
    if getattr(args, "model", None):
        overrides["model"] = args.model
    if getattr(args, "tool_mode", None):
        overrides["tool_mode"] = args.tool_mode
    return Settings(**overrides)


def _print_turn(turn) -> None:
    for t in turn.tools:
        mark = "✓" if t.ok else "✗"
        print(f"  [{mark} {t.name} {t.args}]")
    print(f"asistan> {turn.reply}\n")


async def _chat(args) -> int:
    assistant = build_assistant(_settings(args), mock=args.mock)
    sid = None
    print(f"model: {assistant.model.name}  |  çıkmak için: /q   yeni sohbet: /yeni\n")
    while True:
        try:
            text = input("sen> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if text in {"/q", "/quit", "/çık", "exit"}:
            return 0
        if text in {"/yeni", "/new"}:
            sid = None
            continue
        if not text:
            continue
        turn = await assistant.ask(text, sid)
        sid = turn.session_id
        _print_turn(turn)


async def _ask(args) -> int:
    assistant = build_assistant(_settings(args), mock=args.mock)
    turn = await assistant.ask(" ".join(args.text), args.session)
    _print_turn(turn)
    print(f"(session {turn.session_id}, {turn.seconds:.1f}s)")
    return 0


def _reminders(args) -> int:
    assistant = build_assistant(_settings(args), mock=True)
    store = assistant.store
    if args.action == "export":
        items = store.list_reminders()
        lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//kisisel-asistan//TR"]
        for r in items:
            start = datetime.fromisoformat(r["due_at"])
            lines += ["BEGIN:VEVENT", f"UID:asistan-{r['id']}@localhost", f"DTSTART:{start:%Y%m%dT%H%M00}",
                      f"DTEND:{start + timedelta(minutes=15):%Y%m%dT%H%M00}",
                      "SUMMARY:" + r["text"].replace("\n", " ").replace(",", "\\,").replace(";", "\\;"),
                      "BEGIN:VALARM", "TRIGGER:PT0M", "ACTION:DISPLAY", "DESCRIPTION:Reminder", "END:VALARM",
                      "END:VEVENT"]
        lines.append("END:VCALENDAR")
        out = args.out or "reminders.ics"
        with open(out, "w", encoding="utf-8", newline="\r\n") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"{len(items)} reminder(s) written to {out}")
        return 0
    if args.action == "done":
        ok = store.complete_reminder(args.id)
        print("ok" if ok else "no such open reminder")
        return 0 if ok else 1
    before = datetime.now() if args.action == "due" else None
    items = store.list_reminders(due_before=before)
    for r in items:
        print(f"#{r['id']}  {r['due_at'].replace('T', ' ')}  {r['text']}")
    if not items:
        print("(none)")
    return 0


def _notes(args) -> int:
    assistant = build_assistant(_settings(args), mock=True)
    for n in assistant.store.list_notes(args.query, args.limit):
        print(f"#{n['id']}  {n['created_at'][:16]}  {n['text']}")
    return 0


def _docs(args) -> int:
    assistant = build_assistant(_settings(args), mock=True)
    docs = assistant.toolbox.docs
    if args.action == "index":
        print(f"{docs.refresh(force=True)} chunks from {docs.root}")
        return 0
    for hit in docs.search(" ".join(args.query), 5):
        print(f"[{hit.score}] {hit.path}\n    {hit.text[:160].replace(chr(10), ' ')}")
    return 0


def _serve(args) -> int:
    import uvicorn

    settings = _settings(args)
    app = create_app(settings, mock=args.mock)
    if settings.host not in {"127.0.0.1", "localhost", "::1"} and not settings.api_token:
        print("Refusing to listen on a non-local address without ASISTAN_API_TOKEN.", file=sys.stderr)
        return 2
    print(f"open http://{settings.host}:{settings.port}")
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning")
    return 0


async def _doctor(args) -> int:
    settings = _settings(args)
    assistant = build_assistant(settings)
    health = await assistant.model.health()
    print(f"data folder : {settings.data_dir}")
    print(f"docs folder : {settings.resolved_docs_dir} ({assistant.toolbox.docs.refresh()} chunks)")
    print(f"ollama      : {settings.ollama_url} -> {health['ollama']}")
    print(f"model       : {settings.model} -> {'installed' if health['model_installed'] else 'NOT installed'}")
    if health["ollama"] != "ok":
        print("fix: start Ollama (the desktop app, or `ollama serve`)")
    elif not health["model_installed"]:
        print(f"fix: ollama pull {settings.model}")
    return 0 if health["ollama"] == "ok" and health["model_installed"] else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="asistan", description="Private assistant on your own PC.")
    p.add_argument("--model", help="Ollama model name (default from ASISTAN_MODEL)")
    p.add_argument("--tool-mode", choices=["json", "native"])
    p.add_argument("--mock", action="store_true", help="use the offline scripted model (no Ollama needed)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("chat", help="chat in the terminal")
    a = sub.add_parser("ask", help="ask one question")
    a.add_argument("text", nargs="+")
    a.add_argument("--session")
    sub.add_parser("serve", help="run the web UI on localhost")
    sub.add_parser("doctor", help="check Ollama, model and folders")
    n = sub.add_parser("notes", help="list notes")
    n.add_argument("query", nargs="?")
    n.add_argument("--limit", type=int, default=20)
    r = sub.add_parser("reminders", help="list | due | done ID | export")
    r.add_argument("action", choices=["list", "due", "done", "export"], nargs="?", default="list")
    r.add_argument("id", type=int, nargs="?")
    r.add_argument("--out")
    d = sub.add_parser("docs", help="index | search WORDS")
    d.add_argument("action", choices=["index", "search"])
    d.add_argument("query", nargs="*")
    args = p.parse_args(argv)

    if args.cmd == "chat":
        return asyncio.run(_chat(args))
    if args.cmd == "ask":
        return asyncio.run(_ask(args))
    if args.cmd == "doctor":
        return asyncio.run(_doctor(args))
    if args.cmd == "serve":
        return _serve(args)
    if args.cmd == "notes":
        return _notes(args)
    if args.cmd == "reminders":
        if args.action == "done" and args.id is None:
            p.error("reminders done needs an id")
        return _reminders(args)
    return _docs(args)

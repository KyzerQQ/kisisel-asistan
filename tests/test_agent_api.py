import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from kisisel_asistan.app import create_app
from kisisel_asistan.llm import ModelError, OllamaChat, Reply, ScriptedChat, ToolCall

from .conftest import NOW


# ---- tools ---------------------------------------------------------------------------------
def test_tool_validation_and_errors(toolbox):
    assert not toolbox.run("rm_rf", {}).ok
    bad = toolbox.run("add_note", {"text": ""})
    assert not bad.ok and "invalid arguments" in bad.output
    past = toolbox.run("add_reminder", {"text": "x", "when": "dün 09:00"})
    assert not past.ok and "past" in past.output
    ok = toolbox.run("add_reminder", {"text": "dişçi", "when": "yarın 10:00"})
    assert ok.ok and "2027-01-05 10:00" in ok.output


def test_search_output_is_wrapped_as_data(toolbox):
    out = toolbox.run("search_docs", {"query": "bütçe"}).output
    assert out.startswith('<data source="plan.md">') and "5000" in out


# ---- agent loop ------------------------------------------------------------------------------
async def test_note_flow_goes_through_tool(make_assistant, store):
    turn = await make_assistant().ask("Şunu not al: süt al")
    assert [t.name for t in turn.tools] == ["add_note"] and turn.tools[0].ok
    assert store.list_notes()[0]["text"] == "süt al"
    msgs = store.messages(turn.session_id)
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[1].meta["tools"][0]["name"] == "add_note"


async def test_history_is_sent_and_session_reused(make_assistant):
    model = ScriptedChat()
    a = make_assistant(model)
    t1 = await a.ask("Merhaba")
    await a.ask("Notlarımı göster", t1.session_id)
    sent = model.calls[-2]  # first call of the second turn
    assert sent[0]["role"] == "system" and "2027-01-04 14:00" in sent[0]["content"]
    assert [m["content"] for m in sent[1:]] == ["Merhaba", t1.reply, "Notlarımı göster"]


async def test_tool_step_limit(make_assistant):
    loop = '{"tool": "list_notes", "args": {}}'
    turn = await make_assistant(ScriptedChat([loop] * 10), max_tool_steps=2).ask("x")
    assert len(turn.tools) == 2 and "too many tool steps" in turn.reply


async def test_model_error_is_reported_not_raised(make_assistant):
    class Broken:
        name = "broken"

        async def chat(self, messages, tools=None):
            raise ModelError("cannot reach Ollama")

    turn = await make_assistant(Broken()).ask("selam")
    assert "cannot reach Ollama" in turn.reply


async def test_running_summary(make_assistant, store):
    model = ScriptedChat()
    a = make_assistant(model, history_messages=4, summarize_after=6)
    sid = None
    for i in range(5):
        sid = (await a.ask(f"mesaj {i}", sid)).session_id
    summary, upto = store.get_summary(sid)
    assert summary and upto > 0
    assert store.count_messages(sid, after_id=upto) <= 6
    # the summary now travels in the system prompt
    await a.ask("devam", sid)
    assert "Summary of the earlier conversation" in model.calls[-1][0]["content"] or \
        "Summary of the earlier conversation" in model.calls[-2][0]["content"]


async def test_native_tool_mode(make_assistant, store):
    class Native:
        name = "native"

        def __init__(self):
            self.n = 0
            self.tools_seen = None

        async def chat(self, messages, tools=None):
            self.n += 1
            self.tools_seen = tools
            if self.n == 1:
                return Reply("", [ToolCall("add_note", {"text": "native not"})])
            assert messages[-1]["role"] == "tool"
            return Reply("Kaydettim.")

    model = Native()
    turn = await make_assistant(model, tool_mode="native").ask("not al")
    assert turn.reply == "Kaydettim." and store.list_notes()[0]["text"] == "native not"
    assert {t["function"]["name"] for t in model.tools_seen} >= {"add_note", "search_docs"}


# ---- Ollama client -----------------------------------------------------------------------------
@respx.mock
async def test_ollama_client_parses_tool_calls():
    respx.post("http://ollama:11434/api/chat").mock(return_value=httpx.Response(200, json={
        "message": {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": "add_note", "arguments": {"text": "x"}}}]},
        "prompt_eval_count": 12, "eval_count": 3}))
    reply = await OllamaChat("http://ollama:11434", "qwen2.5:3b").chat([{"role": "user", "content": "x"}])
    assert reply.tool_calls[0].name == "add_note" and reply.prompt_tokens == 12


@respx.mock
async def test_ollama_client_errors_are_friendly():
    respx.post("http://ollama:11434/api/chat").mock(return_value=httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(ModelError, match="ollama pull"):
        await OllamaChat("http://ollama:11434", "nope").chat([])
    respx.post("http://down:11434/api/chat").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(ModelError, match="Is it running"):
        await OllamaChat("http://down:11434", "m").chat([])


# ---- HTTP API ----------------------------------------------------------------------------------
def test_api_end_to_end(settings):
    client = TestClient(create_app(settings, mock=True))
    assert "Kişisel Asistan" in client.get("/").text
    assert client.get("/healthz").json()["model"] == "scripted"
    r = client.post("/api/chat", json={"message": "Şunu not al: API testi"}).json()
    assert r["tools"][0]["name"] == "add_note"
    r2 = client.post("/api/chat", json={"message": "yarın 10:00 dişçiyi hatırlat", "session_id": r["session_id"]})
    assert r2.json()["session_id"] == r["session_id"]
    assert client.get("/api/notes").json()[0]["text"] == "API testi"
    rem = client.get("/api/reminders").json()
    assert rem and client.post(f"/api/reminders/{rem[0]['id']}/done").json() == {"ok": True}
    assert client.post("/api/reminders/999/done").status_code == 404
    assert len(client.get(f"/api/sessions/{r['session_id']}").json()["messages"]) == 4
    assert client.get("/api/sessions/nope").status_code == 404


def test_api_token(settings):
    client = TestClient(create_app(settings.model_copy(update={"api_token": "s3cret"}), mock=True))
    assert client.post("/api/chat", json={"message": "x"}).status_code == 401
    ok = client.post("/api/chat", json={"message": "x"}, headers={"authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    assert client.get("/healthz").status_code == 200  # health stays open


def test_now_is_injected():
    assert NOW.weekday() == 0

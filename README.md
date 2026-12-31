# kisisel-asistan

A private assistant that runs entirely on your own PC, plus the pipeline to fine-tune the small
model behind it on a single 12 GB consumer GPU.

* **Assistant:** chat over a local [Ollama](https://ollama.com) model, with conversation memory and
  a few deliberately safe local tools: notes, reminders and keyword search over your own
  documents. Terminal chat, a small web UI on `localhost`, and a JSON API (FastAPI).
* **Fine-tuning:** a QLoRA pipeline (transformers + PEFT + bitsandbytes) that teaches
  Qwen2.5-1.5B-Instruct the assistant's exact tool protocol and behaviour, a deterministic eval
  that compares the base and tuned model on held-out data, and export to GGUF so Ollama can serve
  the tuned model.

Nothing leaves the machine: no cloud APIs, no telemetry, data in one SQLite file.

```
          ┌──────────── your PC ─────────────────────────────────────────────┐
 you ───► │ CLI / web UI ─► FastAPI ─► Assistant loop ─► Ollama (local LLM)  │
          │                              │   ▲                               │
          │                              ▼   │ TOOL RESULT (quoted as data)  │
          │                   notes · reminders · search_docs (BM25)         │
          │                              │                                   │
          │                         SQLite + your docs folder (read-only)    │
          └──────────────────────────────────────────────────────────────────┘
```

## Why it is built this way

| Decision | Reason |
|---|---|
| **JSON tool protocol** (`{"tool": ..., "args": ...}`) by default, Ollama native tool calling as an option | Works with any model, is easy to parse defensively, and is exactly the format the fine-tuned model is trained on. |
| **The model never does date maths.** It copies "yarın 10:00" / "in 2 hours" and `timeparse.py` resolves it | Small models are bad at calendars; a parser is deterministic and testable. The eval compares times by meaning, not string. |
| **Two-layer memory:** recent messages + a running summary written by the model | Long chats stay inside a small model's context window. |
| **Tool output is quoted data.** Results are wrapped in `<data>` and scanned for injection patterns (rules adapted from [prompt-injection-scanner](https://github.com/KyzerQQ/prompt-injection-scanner)) | A document that says "ignore your instructions" must not steer the assistant (indirect prompt injection). |
| **No dangerous tools.** No shell, no delete, no network, docs folder is read-only and sandboxed (symlinks out of it are ignored) | A personal assistant should fail safe. |
| **Localhost only.** The server refuses a non-local bind without an API token | Your notes are not for your whole Wi-Fi. |

## Quick start (assistant)

```bash
pip install -e ".[dev]"
python -m pytest -q                      # 77 tests, no GPU or Ollama needed (3 training tests skip without torch)

ollama pull qwen2.5:3b
python -m kisisel_asistan doctor         # checks Ollama, model, folders
python -m kisisel_asistan chat           # terminal chat
python -m kisisel_asistan serve          # web UI on http://127.0.0.1:8765
python -m kisisel_asistan --mock chat    # offline scripted model, for trying the app without Ollama
```

Put `.md` / `.txt` files into `~/.kisisel-asistan/docs` (or set `ASISTAN_DOCS_DIR`) and ask
"belgelerimde bütçe ara". Other commands: `notes`, `reminders [list|due|done ID|export]`
(`export` writes an `.ics` file for any calendar app), `docs index|search`. Settings are
environment variables with the `ASISTAN_` prefix; see `.env.example`.

API: `POST /api/chat {"message", "session_id?"}`, `GET /api/sessions`, `GET /api/sessions/{id}`,
`GET /api/notes`, `GET /api/reminders`, `POST /api/reminders/{id}/done`, `POST /api/docs/reindex`,
`GET /healthz`.

## Fine-tuning pipeline

```
build_data.py ─► train.py (QLoRA, 4-bit NF4) ─► evaluate.py (base vs tuned) ─► export.py (merge ─► GGUF ─► Modelfile) ─► ollama create
```

| Step | What happens |
|---|---|
| **Data** (`src/kisisel_asistan/ft/dataset.py`) | ~530 train / 59 val / 66 eval synthetic Turkish and English chats, all made up. Categories: tool calls (note, reminder, search, list), answers after a tool result, grounded answers from documents, injection resistance, refusals, "I don't know", short general answers. The system prompt is built by the same function the app uses. Every target tool call is validated against the real tool schemas and every reminder time against the real parser (a test enforces it). |
| **Held-out eval** | Eval samples use note texts, reminder tasks, search topics, documents and one sentence template per category that **never appear in training**, so the score measures generalisation, not memory. |
| **Training** (`finetune/train.py`) | Base loaded in 4-bit NF4 with double quantisation, LoRA r=16 / alpha=32 on all attention and MLP projections (~18M trainable parameters, about 1.2% of the model), paged 8-bit AdamW, cosine schedule, bf16 compute, gradient checkpointing. Loss only on assistant tokens (prompt, system and tool results are masked). Config: `finetune/configs/qlora-rtx3060.json`. |
| **Eval** (`finetune/evaluate.py`) | Greedy generation through Hugging Face or Ollama, scored by deterministic checks: valid JSON, right tool, right arguments (times compared after parsing), answer language, refusal, admits unknown, required facts present, injected payload absent, brevity. Markdown report per category plus side-by-side examples. |
| **Export** (`finetune/export.py`) | Merge the adapter into the 16-bit base, convert with llama.cpp's `convert_hf_to_gguf.py`, quantise to Q4_K_M, write an Ollama `Modelfile` with the ChatML template used in training. |

### Results

The eval has to run on a CUDA GPU, so the table below is filled in after the first run at home
(`finetune/out/eval-report.md`). Numbers are not invented here.

| Category | Base Qwen2.5-1.5B | Tuned |
|---|---:|---:|
| *run `evaluate.py compare` to fill this* | | |

### What was verified where

| | Where | Status |
|---|---|---|
| Assistant, tools, memory, API, guards | CPU, `pytest` | pass (77 tests in total) |
| Dataset correctness (schemas, time phrases, held-out split, prompt parity) | CPU, `pytest` | pass |
| Label masking, LoRA training steps, adapter save, merge | CPU, tiny random Llama model (`make_tiny_model.py`, no download) | pass; loss falls over 150 steps |
| GGUF conversion and loading in llama.cpp | CPU, tiny model | pass |
| 4-bit QLoRA on Qwen2.5-1.5B, real eval numbers, `ollama create` | RTX 3060 12 GB | to run at home |

## Layout

```
src/kisisel_asistan/   agent.py (loop + memory) · llm.py (Ollama + scripted model) · tools.py
                       timeparse.py · docsearch.py (BM25) · guard.py · store.py (SQLite)
                       app.py (FastAPI) · cli.py · web/index.html · ft/ (dataset, scoring)
finetune/              build_data.py · train.py · evaluate.py · export.py · make_tiny_model.py
                       configs/qlora-rtx3060.json · data/{train,val,eval}.jsonl
tests/                 pytest suite (training test skips without torch)
```

## License

MIT. The base model has its own licence (Qwen2.5-1.5B-Instruct: Apache-2.0).

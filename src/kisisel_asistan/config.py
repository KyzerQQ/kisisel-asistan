"""Settings, read from environment variables prefixed ``ASISTAN_`` (or a ``.env`` file)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_data_dir() -> Path:
    return Path.home() / ".kisisel-asistan"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ASISTAN_", env_file=".env", extra="ignore")

    # Model
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b"
    temperature: float = 0.3
    request_timeout: float = 120.0
    # "json": the model answers with a small JSON object when it needs a tool. Works with any
    #         model and is exactly what the fine-tuned model is trained on.
    # "native": use Ollama's own tool-calling API (models with tool support, e.g. qwen2.5, llama3.1).
    tool_mode: Literal["json", "native"] = "json"

    # Storage
    data_dir: Path = Field(default_factory=_default_data_dir)
    docs_dir: Path | None = None  # folder of .md/.txt files the assistant may search; None = data_dir/docs

    # Behaviour
    language: Literal["auto", "tr", "en"] = "auto"
    max_tool_steps: int = 4
    history_messages: int = 16  # recent messages sent with every request
    summarize_after: int = 40  # older messages get folded into a running summary past this count

    # HTTP server: localhost only by default. Set a token if you expose it to your LAN.
    host: str = "127.0.0.1"
    port: int = 8765
    api_token: str | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "assistant.db"

    @property
    def resolved_docs_dir(self) -> Path:
        return (self.docs_dir or self.data_dir / "docs").expanduser().resolve()

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_docs_dir.mkdir(parents=True, exist_ok=True)

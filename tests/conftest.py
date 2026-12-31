from __future__ import annotations

from datetime import datetime

import pytest

from kisisel_asistan.agent import Assistant
from kisisel_asistan.config import Settings
from kisisel_asistan.docsearch import DocIndex
from kisisel_asistan.llm import ScriptedChat
from kisisel_asistan.store import Store
from kisisel_asistan.tools import ToolBox

NOW = datetime(2027, 1, 4, 14, 0)  # a Monday


@pytest.fixture
def settings(tmp_path):
    s = Settings(data_dir=tmp_path / "data", docs_dir=tmp_path / "docs", _env_file=None)
    s.ensure_dirs()
    return s


@pytest.fixture
def store(settings):
    return Store(settings.db_path)


@pytest.fixture
def docs(settings):
    root = settings.resolved_docs_dir
    (root / "plan.md").write_text("# Plan\n\nProje toplantısı salı 14:00. Bütçe 5000 TL onaylandı.\n", encoding="utf-8")
    (root / "server.txt").write_text("Production runs on port 8080. Backups every night at 02:00.\n", encoding="utf-8")
    return DocIndex(root)


@pytest.fixture
def toolbox(store, docs):
    return ToolBox(store, docs, clock=lambda: NOW)


@pytest.fixture
def make_assistant(settings, store, toolbox):
    def _make(model=None, **overrides):
        s = settings.model_copy(update=overrides)
        return Assistant(s, model or ScriptedChat(), store, toolbox, clock=lambda: NOW)

    return _make

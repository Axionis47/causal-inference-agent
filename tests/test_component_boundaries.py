"""Enforced ownership and ordered public/provider compatibility for the refactor."""

import importlib
import json
from dataclasses import FrozenInstanceError
from hashlib import sha256
from pathlib import Path

import pytest

from backend import model_access
from backend.main import app
from backend.responses import Reply
from scripts.check_dependencies import ROOT, check, module_name

FIXTURES = Path(__file__).parent / "fixtures" / "separation"


def test_repository_component_boundaries():
    sources = {module_name(p, ROOT): p.read_text() for p in (ROOT / "backend").rglob("*.py")}
    assert check(sources) == []


@pytest.mark.parametrize("code", [
    "from backend.analysis_run import evidence",
    "def read():\n from backend.analysis_run.evidence import read",
    "import importlib as loader\nloader.import_module('backend.analysis_run.evidence')",
    "from importlib import import_module as load\nload('backend.analysis_run.evidence')",
    "__import__('backend.analysis_run.evidence')",
    "from importlib import import_module as load\nload('.analysis_run.evidence', package='backend')",
    "import importlib\nimportlib.import_module('.analysis', package=variable)",
    "from backend.models import ExperimentRun",
    "from backend import models",
    "import backend.models as records",
    "from backend.models import *",
    "import importlib\nimportlib.import_module(variable)",
    "from backend.shared import artifacts",
])
def test_disallowed_dependencies_include_local_dynamic_and_reexport(code):
    assert check({"backend.chat.example": code,
                  "backend.shared": "from backend.analysis_run import evidence"})


def test_shared_transport_and_runner_cannot_depend_on_domains():
    assert check({"backend.model_access": "from backend.context.contracts import ContextContent"})
    assert check({"backend.execution.runner": "from backend.chat import exploration"})
    assert check({"backend.analysis_run.service": "from backend.models import Conversation"})


@pytest.mark.parametrize(("module", "source"), [
    ("backend.context.application", "from backend.models import DatasetVersion as Version"),
    ("backend.shared", "from backend import models"),
    ("backend.chat.graph", "from backend import datasets"),
    ("backend.chat.graph", "from backend.datasets import postgres"),
    ("backend.analysis_run.jobs", "__import__('backend.datasets.application')"),
    ("backend.datasets.application", "from sqlalchemy.orm import Session"),
    ("backend.datasets.ports", "from backend.storage import LocalFiles"),
])
def test_dataset_boundary_rejects_framework_and_persistence_bypasses(module, source):
    assert check({module: source})


def test_features_can_use_dataset_port():
    assert check({"backend.context.application": "from backend.datasets.ports import DatasetReader"}) == []


@pytest.mark.parametrize(("module", "source"), [
    ("backend.chat.graph", "from backend.models import SourceMaterial as Source"),
    ("backend.analysis_run.service", "from ..models import ContextRevision as Revision"),
    ("backend.integration.readers", "from backend.models import RevisionSource"),
    ("backend.chat.graph", "from backend.context import postgres"),
    ("backend.chat.graph", "def read():\n from ..context.domain import apply_edits"),
    ("backend.chat.graph", "import importlib as loader\nloader.import_module('backend.context.postgres')"),
    ("backend.chat.graph", "from importlib import import_module\nimport_module(variable)"),
    ("backend.analysis_run.agents", "from backend.context.ports import ChatContext"),
    ("backend.analysis_run.agents", "from backend.shared import ChatContext"),
    ("backend.analysis_run.agent_context", "from backend.context.selection import slot"),
    ("backend.analysis_run.agent_context", "from backend.context import selection"),
    ("backend.context.ports", "from backend.context.application import ContextLibrary"),
    ("backend.context.preparation", "from backend.model_access import structured"),
    ("backend.context.application", "from sqlalchemy.orm import Session"),
    ("backend.context.postgres", "from backend.chat.service import active_revision"),
    ("backend.integration.http", "from backend.context.service import workspace"),
    ("backend.integration.worker", "from backend.context.jobs import process"),
])
def test_context_boundary_rejects_private_dependencies(module, source):
    assert check({module: source, "backend.shared": "from backend.context.ports import ChatContext"})


def test_callers_can_use_named_context_contracts_and_adapters():
    assert not check({
        "backend.chat.graph": "from backend.context.ports import ChatContext",
        "backend.analysis_run.agents": "from backend.context.ports import ContextRevisionReader",
        "backend.analysis_run.agent_context": "from backend.context.selection import project_context",
        "backend.integration.context": "from backend.context.postgres import PostgresContext",
        "backend.context.postgres": "from backend.models import ContextRevision",
    })


@pytest.mark.parametrize(("module", "source"), [
    ("backend.chat.application", "from sqlalchemy.orm import Session"),
    ("backend.chat.workflow", "def read():\n from ..storage import files"),
    ("backend.chat.workflow", "from backend import model_access as transport"),
    ("backend.chat.exploration", "from backend.execution.runner import run"),
    ("backend.chat.persistence", "from backend.chat.postgres import PostgresChat"),
    ("backend.chat.routes", "from backend.models import ChatArtifact"),
    ("backend.integration.chat", "from backend.models import ChatTurn as Turn"),
    ("backend.analysis_run.routes", "from backend.chat.ports import ChatNotFound as Missing"),
    ("backend.analysis_run.service", "from ..chat import postgres"),
    ("backend.analysis_run.service", "from ..chat.ports import *"),
    ("backend.shared", "def receipt():\n from backend.models import ChatContextSelection as Selection"),
    ("backend.shared", "from builtins import __import__ as load\nload('backend.models')"),
    ("backend.shared", "import builtins as b\nb.__import__('backend', fromlist=['models'])"),
    ("backend.analysis_run.service", "import importlib as loader\nloader.import_module('.chat.workflow', 'backend')"),
])
def test_chat_boundary_rejects_adapter_and_persistence_bypasses(module, source):
    assert check({module: source})


def test_analysis_cannot_reexport_an_integration_only_chat_adapter():
    assert check({
        "backend.analysis_run.service": "from backend.integration.chat import PostgresChat",
        "backend.integration.chat": "from backend.chat.postgres import PostgresChat",
    })


def test_named_authorized_chat_scope_and_integration_are_allowed():
    assert check({
        "backend.chat.ports": "from typing import Protocol",
        "backend.integration.analysis_run": "from ..chat.ports import ConversationScope",
        "backend.integration.chat": "from backend.chat.postgres import PostgresChat",
        "backend.chat.postgres": "from backend.models import ChatTurn, Conversation",
        "backend.main": "from backend.chat.ports import ChatNotFound",
    }) == []


@pytest.mark.parametrize("entry", json.loads((FIXTURES / "schemas.json").read_text()),
                         ids=lambda e: e["module"] + "." + e["name"] + str(e["choices"]))
def test_ordered_provider_schema_parity(entry):
    module, name = entry["module"], entry["name"]
    if module == "backend.chat.contracts" and name in {"Contract", "ReplyNumber"}:
        module = "backend.validation"
    if module == "backend.chat.contracts" and name == "Reply":
        module = "backend.responses"
    schema = getattr(importlib.import_module(module), name)
    actual = model_access.provider_schema(schema)
    assert sha256(json.dumps(actual, ensure_ascii=False).encode()).hexdigest() == entry["sha256"]


def test_analysis_runs_is_the_only_analysis_api():
    paths = app.openapi()["paths"]
    assert "post" in paths["/api/analysis-runs"]
    assert not any("/analyses" in path or path.endswith("/analysis-readiness") for path in paths)


def test_prepared_request_is_detached_and_keeps_wire_order():
    payload = {"z": "μ", "a": [1, 2]}
    schema = {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "number"}}}
    request = model_access.prepare(Reply, "unchanged", payload, "test", encoded_schema=schema)
    payload["a"].append(3)
    schema["properties"].clear()
    request.payload["z"] = "other"
    request.schema["properties"].clear()
    assert request.payload_json == '{"z": "μ", "a": [1, 2]}'
    assert list(request.schema["properties"]) == ["z", "a"]
    with pytest.raises(FrozenInstanceError):
        request.system = "changed"

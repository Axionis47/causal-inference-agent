"""Check internal component boundaries, including re-exports and local imports."""

import ast
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("backend.chat", "backend.analysis_run")
CHAT_RECORDS = {"Conversation", "ChatTurn", "ChatArtifact", "ChatContextSelection"}
CHAT_PACKAGE = "backend.chat"
CHAT_POSTGRES = f"{CHAT_PACKAGE}.postgres"
CHAT_PORTS = f"{CHAT_PACKAGE}.ports"
CHAT_ERRORS = {"ChatNotFound", "ChatConflict"}
CHAT_ADAPTERS = {
    f"{CHAT_PACKAGE}.{name}" for name in ("adapters", "delivery", "graph", "postgres", "routes", "worker")
}
CHAT_WIRING = {
    "backend.integration.chat": {
        f"{CHAT_PACKAGE}.adapters": {"ExplorationSandbox", "LocalChatArtifactFiles", "PreparedChatModel"},
        f"{CHAT_PACKAGE}.application": {"ChatApplication"},
        f"{CHAT_PACKAGE}.delivery": {"ProcrastinateChatQueue"},
        CHAT_PORTS: {"ConversationScopeReader"},
        CHAT_POSTGRES: {"PostgresChat"},
        f"{CHAT_PACKAGE}.worker": {"ChatTurnProcessor"},
    },
    "backend.integration.http": {
        f"{CHAT_PACKAGE}.application": {"ChatApplication"},
        f"{CHAT_PACKAGE}.routes": {"router"},
    },
    "backend.main": {CHAT_PORTS: CHAT_ERRORS},
    "backend.integration.analysis_run": {CHAT_PORTS: {"ChatNotFound", "ConversationScope"}},
}

DATASET_RECORDS = {"Dataset", "DatasetVersion"}
DATASET_PACKAGE = "backend.datasets"
DATASET_POSTGRES = f"{DATASET_PACKAGE}.postgres"
DATASET_CORE = {f"{DATASET_PACKAGE}.{name}" for name in ("application", "csv_data", "ports")}
DATASET_WIRING = {
    "backend.integration.datasets": DATASET_CORE | {DATASET_POSTGRES},
    "backend.integration.http": {f"{DATASET_PACKAGE}.application", f"{DATASET_PACKAGE}.routes"},
    "backend.main": {f"{DATASET_PACKAGE}.application"},
}
CONTEXT_PACKAGE = "backend.context"
CONTEXT_POSTGRES = f"{CONTEXT_PACKAGE}.postgres"
CONTEXT_RECORDS = {"ContextPack", "ContextPreparation", "ContextRevision", "RevisionSource", "SourceMaterial"}
CONTEXT_CORE = {
    f"{CONTEXT_PACKAGE}.{name}"
    for name in ("application", "contracts", "domain", "extraction", "persistence", "ports", "preparation", "selection")
}
CONTEXT_ADAPTERS = {f"{CONTEXT_PACKAGE}.{name}" for name in ("delivery", "postgres", "provider", "routes")}
CONTEXT_WIRING = {
    "backend.integration.context": {
        f"{CONTEXT_PACKAGE}.{name}" for name in ("application", "delivery", "persistence", "postgres", "preparation", "provider")
    },
    "backend.integration.http": {f"{CONTEXT_PACKAGE}.application", f"{CONTEXT_PACKAGE}.routes"},
}
CONTEXT_PUBLIC = {
    f"{CONTEXT_PACKAGE}.contracts": {
        "AnalysisBrief", "AppliedQuestion", "BriefClaim", "HistoricalBrief", "BriefVariable", "ColumnIdentity", "ContextContent",
        "ContextEdit", "DatasetStatement", "Relationship", "Statement", "QuestionSelection", "brief_source_keys", "selected_question",
        "empty_content", "statement_entries",
        "Concept", "Participant", "SourceReference", "Status",
    },
    f"{CONTEXT_PACKAGE}.ports": {
        "BoundContextRevision", "ChatContext", "ChatContextProposal", "ContextConflict",
        "ContextNotFound", "ContextRevisionReader", "SavedContextDisplay",
    },
    f"{CONTEXT_PACKAGE}.selection": {"project_context"},
}


def chat_dependency_allowed(module: str, target: str, from_module: str | None, names: set[str]) -> bool:
    if module.startswith(CHAT_PACKAGE + "."):
        return True
    permissions = CHAT_WIRING.get(module, {})
    return (
        from_module in permissions
        and bool(names)
        and names <= permissions[from_module]
        and (target == from_module or target in {f"{from_module}.{name}" for name in names})
    )



def context_dependency_allowed(module: str, target: str, from_module: str | None, names: set[str]) -> bool:
    if module.startswith(CONTEXT_PACKAGE + "."):
        return True
    wiring = CONTEXT_WIRING.get(module, ())
    if target == CONTEXT_PACKAGE:
        return from_module == CONTEXT_PACKAGE and names <= {item.rsplit(".", 1)[1] for item in wiring}
    for public_module, public_names in CONTEXT_PUBLIC.items():
        if target == public_module or target.startswith(public_module + "."):
            if module.startswith("backend.analysis_run.") and names & {"ChatContext", "ChatContextProposal"}:
                return False
            return from_module == public_module and names <= public_names
    return any(target == allowed or target.startswith(allowed + ".") for allowed in wiring)


def module_name(path: Path, root: Path) -> str:
    return ".".join(path.relative_to(root).with_suffix("").parts).removesuffix(".__init__")


def check(sources: dict[str, str]) -> list[str]:
    edges: dict[str, set[str]] = {}
    errors = []
    for module, source in sources.items():
        edges[module] = set()
        tree = ast.parse(source)
        package = module if any(name.startswith(module + ".") for name in sources) else module.rpartition(".")[0]
        import_functions = {"__import__": "__import__", "builtins.__import__": "__import__",
                            "importlib.import_module": "import_module"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for name in node.names:
                    canonical = f"{node.module}.{name.name}"
                    if canonical in import_functions:
                        import_functions[name.asname or name.name] = import_functions[canonical]
            if isinstance(node, ast.Import):
                for name in node.names:
                    if name.name == "importlib":
                        import_functions[(name.asname or name.name) + ".import_module"] = "import_module"
                    elif name.name == "builtins":
                        import_functions[(name.asname or name.name) + ".__import__"] = "__import__"
        for node in ast.walk(tree):
            targets: list[str] = []
            from_module = None
            names: set[str] = set()
            if isinstance(node, ast.Import):
                targets = [name.name for name in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = resolve_name("." * node.level + base, package)
                from_module = base
                names = {name.name for name in node.names}
                targets = [base, *[base + "." + name.name for name in node.names]]
                prohibited = set() if module == DATASET_POSTGRES else DATASET_RECORDS.copy()
                if module not in {CONTEXT_POSTGRES, "backend.models"}:
                    prohibited.update(CONTEXT_RECORDS)
                if module not in {CHAT_POSTGRES, "backend.models"}:
                    prohibited.update(CHAT_RECORDS)
                if module.startswith(CHAT_PACKAGE + "."):
                    prohibited.update(name for name in names if name.startswith("Experiment"))
                if base == "backend.models" and prohibited & {n.name for n in node.names}:
                    errors.append(f"{module}:{node.lineno}: foreign ORM record bypasses the read interface")
            elif isinstance(node, ast.Call):
                function = ast.unparse(node.func)
                if function in import_functions:
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        target = node.args[0].value
                        if target.startswith("."):
                            dynamic_package = next((k.value for k in node.keywords if k.arg == "package"),
                                                   node.args[1] if len(node.args) > 1 else None)
                            if isinstance(dynamic_package, ast.Constant) and isinstance(dynamic_package.value, str):
                                target = resolve_name(target, dynamic_package.value)
                            else:
                                errors.append(f"{module}:{node.lineno}: relative dynamic import requires a literal package")
                        targets = [target]
                        if import_functions[function] == "__import__":
                            fromlist = next((k.value for k in node.keywords if k.arg == "fromlist"),
                                            node.args[3] if len(node.args) > 3 else None)
                            if isinstance(fromlist, (ast.List, ast.Tuple)) and all(
                                isinstance(item, ast.Constant) and isinstance(item.value, str) for item in fromlist.elts
                            ):
                                targets.extend(f"{target}.{item.value}" for item in fromlist.elts)
                            elif fromlist is not None:
                                errors.append(f"{module}:{node.lineno}: dynamic fromlist must be literal")
                            level = next((k.value for k in node.keywords if k.arg == "level"),
                                         node.args[4] if len(node.args) > 4 else None)
                            if level is not None and not (isinstance(level, ast.Constant) and level.value == 0):
                                errors.append(f"{module}:{node.lineno}: use import_module with a literal package for relative dynamic imports")
                    elif module.startswith("backend."):
                        errors.append(f"{module}:{node.lineno}: nonliteral dynamic import cannot be checked")
            for target in targets:
                if module.startswith("backend.") and target.split(".")[0] in {"tests", "historical_analysis"}:
                    errors.append(f"{module}:{node.lineno}: production cannot import historical test fixtures")
                edges[module].add(target)
                if (
                    (target == CHAT_PACKAGE or target.startswith(CHAT_PACKAGE + "."))
                    and not chat_dependency_allowed(module, target, from_module, names)
                ):
                    errors.append(f"{module}:{node.lineno}: private Chat dependency {target}")
                if (
                    (target == CONTEXT_PACKAGE or target.startswith(CONTEXT_PACKAGE + "."))
                    and not context_dependency_allowed(module, target, from_module, names)
                ):
                    errors.append(f"{module}:{node.lineno}: private Context dependency {target}")
                if (
                    target == DATASET_PACKAGE
                    and not module.startswith(f"{DATASET_PACKAGE}.")
                    and not (isinstance(node, ast.ImportFrom) and node.module == DATASET_PACKAGE)
                ):
                    errors.append(f"{module}:{node.lineno}: import the dataset port by name")
                if (
                    target.startswith(f"{DATASET_PACKAGE}.")
                    and not module.startswith(f"{DATASET_PACKAGE}.")
                    and target != f"{DATASET_PACKAGE}.ports"
                    and not target.startswith(f"{DATASET_PACKAGE}.ports.")
                    and not any(
                        target == allowed or target.startswith(allowed + ".")
                        for allowed in DATASET_WIRING.get(module, ())
                    )
                ):
                    errors.append(f"{module}:{node.lineno}: private dataset dependency {target}")
                # ORM module imports hide which owner is accessed. Require named imports.
                if target == "backend.models" and from_module != "backend.models":
                    errors.append(f"{module}:{node.lineno}: import ORM records by name")
                if from_module == "backend.models" and "*" in names:
                    errors.append(f"{module}:{node.lineno}: wildcard ORM imports are prohibited")
    retired = {
        "backend.analysis", "protocols",
        f"{DATASET_PACKAGE}.service", f"{CONTEXT_PACKAGE}.service", f"{CONTEXT_PACKAGE}.jobs",
        f"{CHAT_PACKAGE}.service", f"{CHAT_PACKAGE}.jobs", "backend.integration.readers",
    }
    for module, dependencies in edges.items():
        for target in dependencies:
            if any(target == name or target.startswith(name + ".") for name in retired):
                errors.append(f"{module}: retired dependency {target}")
    for module in sources:
        forbidden = []
        if module in DATASET_CORE:
            forbidden = [*FEATURES, "backend.context", "backend.integration", "backend.auth",
                         "backend.config", "backend.db", "backend.models", "backend.storage",
                         DATASET_POSTGRES, f"{DATASET_PACKAGE}.routes", "fastapi", "sqlalchemy", "psycopg"]
        elif module in CONTEXT_CORE:
            forbidden = [*FEATURES, *CONTEXT_ADAPTERS, "backend.integration", "backend.auth", "backend.config",
                         "backend.db", "backend.jobs", "backend.models", "backend.model_access", "backend.storage",
                         "fastapi", "sqlalchemy", "psycopg", "procrastinate", "langsmith"]
            if module in CONTEXT_PUBLIC:
                forbidden.extend(CONTEXT_CORE - CONTEXT_PUBLIC.keys())
        elif module.startswith(CONTEXT_PACKAGE + "."):
            forbidden = [*FEATURES, "backend.integration"]
        elif module.startswith(CHAT_PACKAGE + "."):
            forbidden = ["backend.analysis_run", "backend.integration"]
            if module not in CHAT_ADAPTERS:
                forbidden.extend([*CHAT_ADAPTERS, "backend.auth", "backend.config", "backend.db",
                                  "backend.execution", "backend.jobs", "backend.model_access", "backend.models",
                                  "backend.storage", "fastapi", "sqlalchemy", "psycopg", "procrastinate",
                                  "langgraph", "langsmith"])
            if module == CHAT_PORTS:
                forbidden.append(CHAT_PACKAGE)
        elif module.startswith("backend.analysis_run.") and module != "backend.analysis_run.routes":
            forbidden = ["backend.integration", "backend.models", "backend.chat", "fastapi", "sqlalchemy",
                         f"{CONTEXT_PACKAGE}.ports.ChatContext", f"{CONTEXT_PACKAGE}.ports.ChatContextProposal"]
        elif module.startswith(("backend.execution", "backend.model_access", "backend.numerical", "backend.validation")):
            forbidden = [*FEATURES, "backend.integration"]
            if module == "backend.model_access":
                forbidden.append("backend.context")
        if not forbidden:
            continue
        todo = [(module, [module])]
        seen = set()
        while todo:
            current, path = todo.pop()
            if current in seen:
                continue
            seen.add(current)
            if current != module and any(
                current == prefix or current.startswith(prefix + ".") for prefix in forbidden
            ):
                errors.append("Forbidden dependency: " + " -> ".join(path))
                break
            todo.extend((target, [*path, target]) for target in edges.get(current, ()))
    return sorted(set(errors))


def main() -> None:
    sources = {module_name(p, ROOT): p.read_text() for p in (ROOT / "backend").rglob("*.py")}
    errors = check(sources)
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Python component boundaries pass ({len(sources)} modules).")


if __name__ == "__main__":
    main()

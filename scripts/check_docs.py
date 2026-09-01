"""Check documentation links, generated API schema and database coverage offline."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def prose(text: str) -> str:
    """Exclude fenced examples from link and heading checks."""
    return re.sub(
        r"^```[^\n]*\n.*?^```[ \t]*$", lambda match: "\n" * match[0].count("\n"), text, flags=re.M | re.S
    )


def anchors(text: str) -> set[str]:
    result = set(re.findall(r'<a\s+(?:id|name)="([^"]+)"', text))
    counts: dict[str, int] = {}
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*#*\s*$", prose(text), re.M):
        slug = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        result.add(f"{slug}-{count}" if count else slug)
    return result


def main() -> int:
    failures: list[str] = []
    documents = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    for document in documents:
        text = document.read_text()
        if "\u2014" in text:
            failures.append(f"{document.relative_to(ROOT)}: em dash in documentation")
        for match in re.finditer(r"\[[^\]\n]*\]\(([^)\n]+)\)", prose(text)):
            address = match[1].strip().strip("<>")
            parsed = urlsplit(address)
            if parsed.scheme or parsed.netloc:
                continue
            target = (document.parent / unquote(parsed.path)).resolve() if parsed.path else document
            line = text[: match.start()].count("\n") + 1
            label = f"{document.relative_to(ROOT)}:{line}"
            if not target.exists():
                failures.append(f"{label}: missing local target {address}")
            elif parsed.fragment and target.suffix == ".md":
                if unquote(parsed.fragment) not in anchors(target.read_text()):
                    failures.append(f"{label}: missing heading {address}")

    # Import contracts only. OpenAPI generation does not connect to PostgreSQL.
    sys.path.insert(0, str(ROOT))
    from alembic.script import ScriptDirectory

    from backend.main import app
    from backend.models import Base

    schema = ROOT / "web/openapi.json"
    if not schema.is_file() or json.loads(schema.read_text()) != app.openapi():
        failures.append("Refresh web/openapi.json with uv run python -m backend.cli openapi")

    reference = ROOT / "docs/data-model.md"
    if reference.is_file():
        tables, _, ledger = reference.read_text().partition("## Migration ledger")
        revisions = ScriptDirectory(str(ROOT / "migrations")).walk_revisions()
        for label, section, expected in (
            ("table", tables, set(Base.metadata.tables)),
            ("revision", ledger, {rev.revision for rev in revisions}),
        ):
            listed = set(re.findall(r"^\| `([^`]+)` \|", section, re.M))
            for name in sorted(expected - listed):
                failures.append(f"Missing {label} in data model: {name}")
            for name in sorted(listed - expected):
                failures.append(f"Stale {label} in data model: {name}")
    else:
        failures.append("Missing docs/data-model.md")

    if failures:
        print("\n".join(failures))
        return 1
    print("Documentation links, OpenAPI schema, domain tables and migration ledger passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors
"""Deterministic CI check preventing stale repository paths in .praxis-bot/."""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from pathlib import Path
from typing import Any

DIR_PREFIXES: tuple[str, ...] = (
    "crates/",
    "tests/",
    "examples/",
    ".praxis-bot/",
)
EXACT_PATHS: frozenset[str] = frozenset(
    {
        "AGENTS.md",
        "Cargo.toml",
        "Makefile",
        "crates",
        "tests",
        "examples",
        ".praxis-bot",
    }
)
FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML mapping using PyYAML when installed, or a minimal stdlib parser."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        return _parse_simple_routing_yaml(text)


def _parse_simple_routing_yaml(text: str) -> dict[str, Any]:
    """Fallback parser for routing.yaml / models.yaml subset when PyYAML is absent."""
    result: dict[str, Any] = {}
    current_top_list: list[Any] | None = None
    current_route: dict[str, Any] | None = None
    current_route_list_key: str | None = None

    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        content = stripped.strip()

        if indent == 0 and content.endswith(":"):
            key = content[:-1].strip()
            current_top_list = []
            result[key] = current_top_list
            current_route = None
            current_route_list_key = None
        elif indent == 2 and current_top_list is not None and content.startswith("- "):
            item_body = content[2:].strip()
            if ":" in item_body:
                k, v = item_body.split(":", 1)
                current_route = {k.strip(): _strip_quotes(v.strip())}
                current_top_list.append(current_route)
                current_route_list_key = None
            else:
                current_top_list.append(_strip_quotes(item_body))
                current_route = None
        elif indent == 4 and current_route is not None:
            if content.endswith(":"):
                current_route_list_key = content[:-1].strip()
                current_route[current_route_list_key] = []
            elif ":" in content:
                k, v = content.split(":", 1)
                current_route[k.strip()] = _strip_quotes(v.strip())
                current_route_list_key = None
        elif (
            indent == 6
            and current_route is not None
            and current_route_list_key is not None
            and content.startswith("- ")
        ):
            current_route[current_route_list_key].append(_strip_quotes(content[2:].strip()))

    return result


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _is_within_root(candidate: Path, repo_root_real: str) -> bool:
    real = os.path.realpath(candidate)
    return real == repo_root_real or real.startswith(repo_root_real + os.sep)


def path_exists_in_repo(repo_root: Path, repo_root_real: str, rel_ref: str) -> bool:
    cleaned = rel_ref.strip()
    if not cleaned or cleaned.startswith("/"):
        return False

    if any(ch in cleaned for ch in "*?["):
        pattern = str(repo_root / cleaned)
        matches = glob.glob(pattern, recursive=True)
        return bool(matches) and all(_is_within_root(Path(m), repo_root_real) for m in matches)

    target = repo_root / cleaned
    return target.exists() and _is_within_root(target, repo_root_real)


def is_candidate_repo_path(token: str) -> bool:
    cleaned = token.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return False
    return cleaned in EXACT_PATHS or cleaned.startswith(DIR_PREFIXES)


def _extract_inline_path_tokens(markdown_text: str) -> list[tuple[int, str]]:
    """Return (line_number, token) pairs for inline backticked repo path references."""
    def _blank_fenced(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    sanitized = FENCED_BLOCK_RE.sub(_blank_fenced, markdown_text)
    found: list[tuple[int, str]] = []
    for line_idx, line in enumerate(sanitized.splitlines(), start=1):
        for match in INLINE_CODE_RE.finditer(line):
            token = match.group(1).strip()
            if is_candidate_repo_path(token):
                found.append((line_idx, token))
    return found


def verify_repo_context(repo_root: Path) -> tuple[int, list[str]]:
    """Verify routing.yaml paths and backticked Markdown references under .praxis-bot/."""
    repo_root = repo_root.resolve()
    repo_root_real = os.path.realpath(repo_root)
    errors: list[str] = []
    checked = 0

    routing_path = repo_root / ".praxis-bot" / "routing.yaml"
    if not routing_path.is_file():
        return 0, [f".praxis-bot/routing.yaml: missing required routing file ({routing_path})"]

    routing = load_yaml_file(routing_path)

    for entry in routing.get("base_context", []) or []:
        checked += 1
        if not path_exists_in_repo(repo_root, repo_root_real, str(entry)):
            errors.append(f".praxis-bot/routing.yaml (base_context): broken path '{entry}'")

    for route in routing.get("routes", []) or []:
        route_id = route.get("id", "<unnamed>")
        pack = route.get("pack")
        if pack:
            checked += 1
            if not path_exists_in_repo(repo_root, repo_root_real, str(pack)):
                errors.append(
                    f".praxis-bot/routing.yaml (route '{route_id}' pack): broken path '{pack}'"
                )
        for search_root in route.get("search_roots", []) or []:
            checked += 1
            if not path_exists_in_repo(repo_root, repo_root_real, str(search_root)):
                errors.append(
                    f".praxis-bot/routing.yaml (route '{route_id}' search_roots): broken path '{search_root}'"
                )

    markdown_files: list[Path] = []
    invariants_path = repo_root / ".praxis-bot" / "invariants.md"
    if invariants_path.is_file():
        markdown_files.append(invariants_path)
    else:
        errors.append(".praxis-bot/invariants.md: missing required invariants file")

    areas_dir = repo_root / ".praxis-bot" / "areas"
    if areas_dir.is_dir():
        markdown_files.extend(sorted(areas_dir.glob("*.md")))
    else:
        errors.append(".praxis-bot/areas: missing required area context directory")

    for md_file in markdown_files:
        rel_md = md_file.relative_to(repo_root).as_posix()
        text = md_file.read_text(encoding="utf-8")
        for line_no, token in _extract_inline_path_tokens(text):
            checked += 1
            if not path_exists_in_repo(repo_root, repo_root_real, token):
                errors.append(f"{rel_md}:{line_no}: broken repo path reference `{token}`")

    return checked, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify all repository path references in .praxis-bot/ exist at HEAD."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to the repository root (defaults to two levels above scripts/).",
    )
    args = parser.parse_args(argv)

    checked, errors = verify_repo_context(args.repo_root)
    if errors:
        print(f"Context reference verification FAILED ({len(errors)} broken reference(s) out of {checked} checked):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"Context reference verification OK ({checked} path references verified at HEAD).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

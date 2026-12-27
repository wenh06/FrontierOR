"""Problem and public-instance profiling (pure Python, zero LLM cost)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from frontieror import Problem

MAX_CHECKER_CHARS = 12_000
MAX_SCHEMA_CHARS = 8_000
MAX_JSON_SCHEMA_CHARS = 8_000


@dataclass(frozen=True)
class InstanceProfile:
    """Compact structural and scale summary of one public instance JSON."""

    name: str
    path: Path
    time_limit_s: int
    size_bytes: int
    summary: str


@dataclass(frozen=True)
class ProblemProfile:
    """Structured problem context shared across planner, coder, stress generator, and evolver."""

    slug: str
    name: str
    objective: str
    description: str
    instance_schema: str
    solution_schema: str
    solution_json_schema: str
    instances: list[InstanceProfile] = field(default_factory=list)
    has_large_public: bool = False
    checker_source: str | None = None
    checker_files: list[str] = field(default_factory=list)

    def format_instances_section(self) -> str:
        if not self.instances:
            return "(No public instances available.)"
        lines: list[str] = []
        for inst in self.instances:
            kb = inst.size_bytes / 1024.0
            lines.append(f"### `{inst.name}` (time_limit={inst.time_limit_s}s, size={kb:.1f} KB)")
            lines.append(inst.summary)
        return "\n".join(lines)

    def format_checker_section(self) -> str:
        if not self.checker_source:
            return (
                "No checker source was published locally for this problem. "
                "Verify every constraint and recompute `objective_value` strictly from the problem statement."
            )
        header = ""
        if self.checker_files:
            header = f"Checker directory files: {', '.join(self.checker_files)}\n\n"
        return f"{header}```python\n{self.checker_source}\n```"

    def to_markdown(self) -> str:
        scale_note = (
            "Includes medium/large public instance(s)."
            if self.has_large_public
            else "TINY-ONLY PUBLIC INSTANCES: hidden evaluation will include much larger instances; "
            "naive exponential or unpruned formulations will time out and score 0!"
        )
        parts = [
            f"# Problem Profile: {self.name} (`{self.slug}`)",
            f"- **Objective Direction**: `{self.objective}`",
            f"- **Public Instance Coverage**: {len(self.instances)} instance(s) — {scale_note}",
            "",
            "## Public Instance Summaries",
            self.format_instances_section(),
            "",
            "## Problem Statement",
            self.description.strip(),
            "",
            "## Instance Schema (Annotated Example)",
            f"```json\n{_truncate(self.instance_schema, MAX_SCHEMA_CHARS)}\n```",
            "",
            "## Solution Output Schema (Annotated Example)",
            f"```json\n{_truncate(self.solution_schema, MAX_SCHEMA_CHARS)}\n```",
            "",
            "## Formal Solution JSON Schema",
            f"```json\n{_truncate(self.solution_json_schema, MAX_JSON_SCHEMA_CHARS)}\n```",
            "",
            "## Published Feasibility Checker",
            self.format_checker_section(),
        ]
        return "\n".join(parts)


def profile_problem(problem: Problem) -> ProblemProfile:
    """Inspect a Problem's schemas, public instances, and optional checker without calling any LLM."""
    inst_profiles: list[InstanceProfile] = []
    has_large = False

    for inst in problem.instances:
        size_bytes = inst.path.stat().st_size if inst.path.is_file() else 0
        summary = _summarize_instance_file(inst.path)
        lowered = inst.name.lower()
        if any(tag in lowered for tag in ("large", "medium", "big", "hard")) or size_bytes >= 32_768:
            has_large = True
        inst_profiles.append(
            InstanceProfile(
                name=inst.name,
                path=inst.path,
                time_limit_s=inst.time_limit_s,
                size_bytes=size_bytes,
                summary=summary,
            )
        )

    checker_source: str | None = None
    checker_files: list[str] = []
    if problem.checker and problem.checker.is_file():
        checker_dir = problem.checker.parent
        if checker_dir.is_dir():
            checker_files = sorted(p.name for p in checker_dir.iterdir() if p.is_file())
        raw_checker = problem.checker.read_text(encoding="utf-8", errors="replace").strip()
        checker_source = _truncate(raw_checker, MAX_CHECKER_CHARS)

    return ProblemProfile(
        slug=problem.slug,
        name=problem.name,
        objective=problem.objective,
        description=problem.description,
        instance_schema=problem.instance_schema,
        solution_schema=problem.solution_schema,
        solution_json_schema=problem.solution_json_schema,
        instances=inst_profiles,
        has_large_public=has_large,
        checker_source=checker_source,
        checker_files=checker_files,
    )


def load_sample_instance_snippet(profile: ProblemProfile, max_chars: int = 6_000) -> str:
    """Return a compact JSON snippet of the smallest public instance for stress-generator grounding."""
    if not profile.instances:
        return "{}"
    smallest = min(profile.instances, key=lambda item: item.size_bytes)
    if not smallest.path.is_file():
        return "{}"
    raw_text = smallest.path.read_text(encoding="utf-8", errors="replace")
    if len(raw_text) <= max_chars:
        return raw_text
    try:
        data = json.loads(raw_text)
        trimmed = _trim_json(data, max_items=6, depth=0)
        return _truncate(json.dumps(trimmed, indent=2, ensure_ascii=False), max_chars)
    except json.JSONDecodeError:
        return _truncate(raw_text, max_chars)


def _summarize_instance_file(path: Path) -> str:
    if not path.is_file():
        return "- (file missing)"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return f"- (failed to parse JSON: {exc})"
    if not isinstance(data, dict):
        return f"- root type: `{type(data).__name__}`"

    lines: list[str] = []
    for key, value in list(data.items())[:40]:
        lines.append(f"- `{key}`: {_describe_value(value, depth=0)}")
    if len(data) > 40:
        lines.append(f"- ... ({len(data) - 40} more top-level keys)")
    return "\n".join(lines) if lines else "- (empty JSON object)"


def _describe_value(value: Any, *, depth: int) -> str:
    if value is None or isinstance(value, bool):
        return repr(value)
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return repr(value if len(value) <= 40 else value[:37] + "...")
    if isinstance(value, list):
        n = len(value)
        if n == 0:
            return "list[0]"
        first = value[0]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value[:50]):
            nums = [x for x in value if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
            if nums:
                return f"list[{n}] of numbers (min={min(nums):g}, max={max(nums):g})"
        if isinstance(first, list):
            inner_lens = {len(row) for row in value[:50] if isinstance(row, list)}
            shape = f"{n}x{next(iter(inner_lens))}" if len(inner_lens) == 1 else f"{n}x(ragged)"
            elem_desc = _describe_value(first[0], depth=depth + 1) if first and depth < 1 else "items"
            return f"matrix[{shape}] of {elem_desc}"
        if isinstance(first, dict):
            sample_keys = list(first.keys())[:8]
            suffix = ", ..." if len(first) > 8 else ""
            return f"list[{n}] of dicts (keys: {', '.join(sample_keys)}{suffix})"
        if depth < 1:
            return f"list[{n}] (first={_describe_value(first, depth=depth + 1)})"
        return f"list[{n}] of {type(first).__name__}"
    if isinstance(value, dict):
        n = len(value)
        if n == 0:
            return "dict{0}"
        keys = list(value.keys())
        sample_keys = ", ".join(repr(k) for k in keys[:5])
        first_val = value[keys[0]]
        if depth < 1:
            val_desc = _describe_value(first_val, depth=depth + 1)
            return f"dict{{{n}}} (sample keys: {sample_keys}; value example: {val_desc})"
        return f"dict{{{n}}} (sample keys: {sample_keys})"
    return type(value).__name__


def _trim_json(obj: Any, *, max_items: int, depth: int) -> Any:
    if depth >= 4:
        return "..."
    if isinstance(obj, list):
        if len(obj) <= max_items:
            return [_trim_json(x, max_items=max_items, depth=depth + 1) for x in obj]
        return [_trim_json(x, max_items=max_items, depth=depth + 1) for x in obj[:max_items]] + [
            f"... ({len(obj) - max_items} more items)"
        ]
    if isinstance(obj, dict):
        items = list(obj.items())
        trimmed = {k: _trim_json(v, max_items=max_items, depth=depth + 1) for k, v in items[:max_items]}
        if len(items) > max_items:
            trimmed["__truncated__"] = f"{len(items) - max_items} more keys"
        return trimmed
    return obj


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    omitted = len(text) - max_chars
    return f"{text[:half]}\n\n... [truncated {omitted} chars] ...\n\n{text[-half:]}"

"""Safe subprocess execution of LLM-generated synthetic stress-test instance generators."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from frontieror import Instance, Problem, Tools

MAX_STRESS_FILE_BYTES = 8 * 1024 * 1024  # 8 MB cap per synthetic instance
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

_RUNNER_TEMPLATE = r"""
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
max_instances = int(sys.argv[3])
max_bytes = int(sys.argv[4])

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
sample_instances = {}
for name, file_path in manifest["samples"].items():
    p = Path(file_path)
    if p.is_file():
        sample_instances[name] = json.loads(p.read_text(encoding="utf-8"))

# --- user generator code ---
__GENERATOR_CODE__
# --- end user generator code ---

if "generate_stress_instances" not in globals() or not callable(generate_stress_instances):
    raise RuntimeError("Missing callable `generate_stress_instances(sample_instances)`")

raw_items = generate_stress_instances(sample_instances)
if isinstance(raw_items, dict):
    items = [(str(k), v) for k, v in raw_items.items()]
elif isinstance(raw_items, list):
    items = []
    for idx, entry in enumerate(raw_items):
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            items.append((str(entry[0]), entry[1]))
        elif isinstance(entry, dict) and "name" in entry and "instance" in entry:
            items.append((str(entry["name"]), entry["instance"]))
        elif isinstance(entry, dict):
            items.append((f"stress_{idx + 1}", entry))
else:
    raise TypeError(f"Expected list or dict from generate_stress_instances, got {type(raw_items).__name__}")

written = []
out_dir.mkdir(parents=True, exist_ok=True)
for idx, (name, inst_data) in enumerate(items[:max_instances]):
    if not isinstance(inst_data, dict) or not inst_data:
        raise ValueError(f"Synthetic instance {name!r} must be a non-empty JSON object")
    encoded = json.dumps(inst_data, allow_nan=False).encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError(f"Synthetic instance {name!r} exceeds {max_bytes} bytes ({len(encoded)} bytes)")
    safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in name).strip("._-") or f"stress_{idx + 1}"
    if not safe.startswith("stress"):
        safe = f"stress_{safe}"
    target = out_dir / f"{safe}.json"
    target.write_bytes(encoded)
    written.append({"name": safe, "path": str(target), "size_bytes": len(encoded)})

print(json.dumps({"written": written}))
"""


def execute_stress_generator(
    *,
    generator_code: str,
    problem: Problem,
    tools: Tools,
    stress_time_limit_s: int = 20,
    max_instances: int = 2,
    exec_timeout_s: int = 20,
) -> tuple[list[Instance], str | None]:
    """Run LLM-authored `generate_stress_instances` in an isolated subprocess with a strict timeout.

    Returns:
        ``(instances, error_message)`` where ``error_message`` is ``None`` on success.
    """
    out_dir = tools.runs_dir / "stress_instances"
    out_dir.mkdir(parents=True, exist_ok=True)
    public_names = {inst.name for inst in problem.instances}

    samples = {inst.name: str(inst.path) for inst in problem.instances if inst.path.is_file()}
    manifest = {"samples": samples}

    with tempfile.TemporaryDirectory(prefix="frontieror_stress_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        manifest_file = tmp_path / "manifest.json"
        manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

        runner_file = tmp_path / "run_gen.py"
        runner_source = _RUNNER_TEMPLATE.replace("__GENERATOR_CODE__", generator_code)
        runner_file.write_text(runner_source, encoding="utf-8")

        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(runner_file),
                    str(manifest_file),
                    str(out_dir),
                    str(max_instances),
                    str(MAX_STRESS_FILE_BYTES),
                ],
                capture_output=True,
                text=True,
                timeout=exec_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return [], f"Stress generator timed out after {exec_timeout_s}s."

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        return [], f"Stress generator exited with code {proc.returncode}:\n{err_tail}"

    stdout_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not stdout_lines:
        return [], "Stress generator produced no output."

    try:
        payload = json.loads(stdout_lines[-1])
        written = payload.get("written") or []
    except json.JSONDecodeError as exc:
        return [], f"Stress generator stdout was not valid JSON: {exc}"

    instances: list[Instance] = []
    seen_names: set[str] = set()
    for entry in written:
        name = _sanitize_name(str(entry.get("name", "stress")))
        if name in public_names or name in seen_names:
            name = f"{name}_{len(seen_names) + 1}"
        path = Path(entry["path"])
        if path.is_file():
            seen_names.add(name)
            instances.append(Instance(name=name, path=path, time_limit_s=int(stress_time_limit_s)))

    if not instances:
        return [], "Stress generator returned 0 valid instances."
    return instances, None


def _sanitize_name(name: str) -> str:
    cleaned = SAFE_NAME_RE.sub("_", name).strip("._-")
    return cleaned or "stress_instance"

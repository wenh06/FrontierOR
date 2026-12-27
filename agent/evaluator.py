"""Static preflight guards, sandbox evaluation, and competition-aligned candidate ranking."""

from __future__ import annotations

import ast
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from frontieror import Instance, InstanceResult, Problem, Report, Tools
from frontieror.constants import ENTRY
from frontieror.tools import DATA_LOADER

FORBIDDEN_COMMERCIAL_SOLVERS = {
    "gurobipy",
    "cplex",
    "docplex",
    "mosek",
    "xpress",
    "amplpy",
    "hexaly",
}

MAX_SOLUTION_BYTES_WARN = 12 * 1024 * 1024  # 12 MB warning threshold (sandbox hard cap is 16 MB)


@dataclass
class CandidateRecord:
    """One evaluated candidate algorithm with public and synthetic stress metrics."""

    candidate_id: str
    strategy_name: str
    stage: str
    code: str
    parent_id: str | None = None
    provider: str | None = None
    model: str | None = None
    static_issues: list[str] = field(default_factory=list)
    public_results: list[InstanceResult] = field(default_factory=list)
    stress_results: list[InstanceResult] = field(default_factory=list)
    public_score: float = 0.0
    stress_score: float = 0.0
    mean_time_share: float = 1.0
    max_json_bytes: int = 0

    @property
    def public_total(self) -> int:
        return len(self.public_results)

    @property
    def public_passed(self) -> int:
        return sum(1 for r in self.public_results if r.ok)

    @property
    def all_public_passed(self) -> bool:
        return self.public_total > 0 and self.public_passed == self.public_total

    @property
    def stress_total(self) -> int:
        return len(self.stress_results)

    @property
    def stress_passed(self) -> int:
        return sum(1 for r in self.stress_results if r.ok)

    @property
    def public_objectives(self) -> dict[str, float]:
        return {r.instance: r.objective for r in self.public_results if r.ok and r.objective is not None}

    @property
    def stress_objectives(self) -> dict[str, float]:
        return {r.instance: r.objective for r in self.stress_results if r.ok and r.objective is not None}

    def all_failures(self) -> list[InstanceResult]:
        return [r for r in (*self.public_results, *self.stress_results) if not r.ok]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "strategy_name": self.strategy_name,
            "stage": self.stage,
            "parent_id": self.parent_id,
            "provider": self.provider,
            "model": self.model,
            "public_passed": self.public_passed,
            "public_total": self.public_total,
            "stress_passed": self.stress_passed,
            "stress_total": self.stress_total,
            "public_score": round(self.public_score, 6),
            "stress_score": round(self.stress_score, 6),
            "mean_time_share": round(self.mean_time_share, 4),
            "max_json_bytes": self.max_json_bytes,
            "public_results": [
                {
                    "instance": r.instance,
                    "status": r.status,
                    "objective": r.objective,
                    "wall_s": round(r.wall_s, 3),
                    "time_limit_s": r.time_limit_s,
                    "message": r.message[:300],
                }
                for r in self.public_results
            ],
            "stress_results": [
                {
                    "instance": r.instance,
                    "status": r.status,
                    "objective": r.objective,
                    "wall_s": round(r.wall_s, 3),
                    "time_limit_s": r.time_limit_s,
                    "message": r.message[:300],
                }
                for r in self.stress_results
            ],
        }


def static_preflight_check(code: str) -> list[str]:
    """Fast AST-based check catching fatal sandbox errors before wasting execution time."""
    issues: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    has_solve = any(isinstance(node, ast.FunctionDef) and node.name == "solve" for node in tree.body)
    if not has_solve:
        issues.append("Missing top-level function `def solve(instance, time_limit_s) -> dict`.")

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    # Critical sandbox ABI trap: importing both highspy and ortools in the same Python process crashes libhighs.
    if "highspy" in imported_roots and "ortools" in imported_roots:
        issues.append(
            "FATAL SANDBOX ABI TRAP: Do NOT import both `highspy` and `ortools` in the same Python process "
            "(libhighs symbol collision crashes with ImportError). Choose ONE solver per process, use "
            "`ortools.linear_solver.pywraplp` (bundles HiGHS + SCIP cleanly alongside CP-SAT), or isolate "
            "the secondary solver in a `subprocess`."
        )

    bad_solvers = sorted(imported_roots & FORBIDDEN_COMMERCIAL_SOLVERS)
    if bad_solvers:
        issues.append(
            f"Unavailable commercial solver package(s) imported: {', '.join(bad_solvers)}. "
            "Use only pre-installed open-source packages (highspy, ortools, scipy, pulp, pyomo, networkx, numpy)."
        )

    for node in tree.body:
        if _is_main_guard(node):
            issues.append(
                "Do NOT include an `if __name__ == '__main__':` block; the evaluation harness appends its own loader."
            )
            break

    # Catch silent NameError bugs (e.g., undefined variables inside try/except fallback branches).
    issues.extend(_check_undefined_names(code))

    return issues


def _check_undefined_names(code: str) -> list[str]:
    """Use `ruff` (when installed) to catch F821/F823 undefined-name bugs that try/except blocks hide."""
    ruff_bin = shutil.which("ruff")
    if not ruff_bin:
        candidate = Path(sys.executable).parent / "ruff"
        if candidate.is_file():
            ruff_bin = str(candidate)
    if not ruff_bin:
        return []
    try:
        proc = subprocess.run(
            [ruff_bin, "check", "--select", "F821,F823", "--output-format", "concise", "--stdin-filename", "solve.py", "-"],
            input=code,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return []
    if proc.returncode == 0:
        return []
    found = [line.strip() for line in proc.stdout.splitlines() if "F821" in line or "F823" in line]
    if not found:
        return []
    preview = "; ".join(found[:5])
    suffix = f" (+{len(found) - 5} more)" if len(found) > 5 else ""
    return [f"Undefined variable(s) detected by static check (would cause silent NameError): {preview}{suffix}"]


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    left, right = test.left, test.comparators[0]
    pair = (
        isinstance(left, ast.Name) and left.id == "__name__" and isinstance(right, ast.Constant) and right.value == "__main__"
    )
    rev_pair = (
        isinstance(right, ast.Name) and right.id == "__name__" and isinstance(left, ast.Constant) and left.value == "__main__"
    )
    return pair or rev_pair


def evaluate_candidate(
    *,
    candidate_id: str,
    strategy_name: str,
    stage: str,
    code: str,
    tools: Tools,
    problem: Problem,
    stress_instances: list[Instance] | None = None,
    parent_id: str | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> CandidateRecord:
    """Run static preflight, public instances via `tools.test`, and optional stress instances."""
    record = CandidateRecord(
        candidate_id=candidate_id,
        strategy_name=strategy_name,
        stage=stage,
        code=code,
        parent_id=parent_id,
        provider=provider,
        model=model,
    )

    issues = static_preflight_check(code)
    if issues:
        record.static_issues = issues
        return record

    public_report: Report = tools.test(code)
    record.public_results = list(public_report.results)
    record.max_json_bytes = _max_solution_bytes(record.public_results)

    # Only invest wall-clock time in stress testing if the candidate passes all public instances.
    if record.all_public_passed and stress_instances:
        record.stress_results = run_stress_instances(
            code=code,
            tools=tools,
            problem=problem,
            stress_instances=stress_instances,
            run_tag=candidate_id,
        )
        record.max_json_bytes = max(record.max_json_bytes, _max_solution_bytes(record.stress_results))

    return record


def run_stress_instances(
    *,
    code: str,
    tools: Tools,
    problem: Problem,
    stress_instances: list[Instance],
    run_tag: str,
) -> list[InstanceResult]:
    """Run candidate code on synthetic stress instances using the toolkit's Runner when available."""
    runner = getattr(tools, "_runner", None)
    if runner is None or not stress_instances:
        return []

    base_dir = tools.runs_dir / f"stress-{run_tag}"
    algo_dir = base_dir / "algorithm"
    algo_dir.mkdir(parents=True, exist_ok=True)
    source = (code.rstrip() + DATA_LOADER).rstrip() + "\n"
    (algo_dir / ENTRY).write_text(source, encoding="utf-8")

    results: list[InstanceResult] = []
    for inst in stress_instances:
        keep_dir = base_dir / inst.name
        results.append(runner.run(algo_dir, problem, inst, keep_dir))
    return results


def score_and_rank(candidates: list[CandidateRecord], objective: str) -> list[CandidateRecord]:
    """Compute competition-aligned relative scores and time shares across the candidate pool, returning best first.

    Uses a Consensus Guard for synthetic stress instances: a synthetic instance counts toward ranking only if
    at least one candidate succeeded on it OR candidates diverged with runtime issues (timeout/crash/too_large),
    preventing a buggy synthetic instance from penalizing valid algorithms.
    """
    if not candidates:
        return []

    is_min = objective.strip().lower().startswith("min")

    public_names = _collect_instance_names(candidates, stress=False)
    all_stress_names = _collect_instance_names(candidates, stress=True)
    trusted_stress_names = _filter_trusted_stress_instances(candidates, all_stress_names)

    public_scores = _compute_pool_scores(candidates, public_names, is_min=is_min, stress=False)
    stress_scores = _compute_pool_scores(candidates, trusted_stress_names, is_min=is_min, stress=True)

    for idx, cand in enumerate(candidates):
        cand.public_score = public_scores[idx]
        cand.stress_score = stress_scores[idx]
        cand.mean_time_share = _compute_mean_time_share(cand, public_names, trusted_stress_names)

    def sort_key(cand: CandidateRecord) -> tuple[Any, ...]:
        trusted_stress_passed = sum(1 for r in cand.stress_results if r.ok and r.instance in trusted_stress_names)
        return (
            1 if cand.all_public_passed else 0,
            cand.public_passed,
            trusted_stress_passed,
            round(cand.public_score, 6),
            round(cand.stress_score, 6),
            -round(cand.mean_time_share, 4),
        )

    return sorted(candidates, key=sort_key, reverse=True)


def format_leaderboard(ranked: list[CandidateRecord], objective: str) -> str:
    """Render a compact Markdown leaderboard for logging and evolution prompts."""
    if not ranked:
        return "(No candidates evaluated yet.)"

    lines = [
        f"Objective direction: `{objective}` (higher relative score is better, max 1.000; lower time share is better).",
        "",
        "| Rank | ID | Strategy | Stage | Public | Stress | Pub Score | Stress Score | Time Share | Objectives & Notes |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for rank, cand in enumerate(ranked, start=1):
        notes: list[str] = []
        for r in cand.public_results:
            if r.ok and r.objective is not None:
                notes.append(f"{r.instance}={r.objective:g} ({r.wall_s:.1f}s/{r.time_limit_s}s)")
            else:
                notes.append(f"{r.instance}=FAIL({r.status})")
        for r in cand.stress_results:
            if r.ok and r.objective is not None:
                notes.append(f"[S]{r.instance}={r.objective:g} ({r.wall_s:.1f}s/{r.time_limit_s}s)")
            else:
                notes.append(f"[S]{r.instance}=FAIL({r.status})")
        if cand.static_issues:
            notes.append(f"STATIC_FAIL({cand.static_issues[0][:60]})")
        if cand.max_json_bytes >= MAX_SOLUTION_BYTES_WARN:
            notes.append(f"JSON={cand.max_json_bytes / (1024 * 1024):.1f}MB!")

        stress_col = f"{cand.stress_passed}/{cand.stress_total}" if cand.stress_total else "-"
        stress_score_col = f"{cand.stress_score:.4f}" if cand.stress_total else "-"
        lines.append(
            f"| {rank} | `{cand.candidate_id}` | {cand.strategy_name} | {cand.stage} | "
            f"{cand.public_passed}/{cand.public_total} | {stress_col} | "
            f"{cand.public_score:.4f} | {stress_score_col} | {cand.mean_time_share:.3f} | "
            f"{'; '.join(notes)} |"
        )
    return "\n".join(lines)


def _collect_instance_names(candidates: list[CandidateRecord], *, stress: bool) -> list[str]:
    seen: list[str] = []
    for cand in candidates:
        results = cand.stress_results if stress else cand.public_results
        for res in results:
            if res.instance not in seen:
                seen.append(res.instance)
    return seen


def _filter_trusted_stress_instances(candidates: list[CandidateRecord], stress_names: list[str]) -> list[str]:
    """Keep stress instances proven feasible by at least one candidate (or showing runtime scaling limits)."""
    trusted: list[str] = []
    for name in stress_names:
        outcomes = [r for cand in candidates for r in cand.stress_results if r.instance == name]
        if any(r.ok for r in outcomes):
            trusted.append(name)
        elif any(r.status in {"timeout", "too_large"} for r in outcomes):
            # Even if all candidates timed out, timeout is a genuine scalability signal to expose in diagnostics.
            trusted.append(name)
    return trusted


def _compute_pool_scores(
    candidates: list[CandidateRecord],
    instance_names: list[str],
    *,
    is_min: bool,
    stress: bool,
) -> list[float]:
    if not instance_names:
        return [0.0 for _ in candidates]

    per_inst_best: dict[str, float] = {}
    per_inst_vals: dict[str, list[float]] = {}
    for name in instance_names:
        vals: list[float] = []
        for cand in candidates:
            res = _find_result(cand, name, stress=stress)
            if res and res.ok and res.objective is not None and math.isfinite(res.objective):
                vals.append(float(res.objective))
        if vals:
            per_inst_vals[name] = vals
            per_inst_best[name] = min(vals) if is_min else max(vals)

    totals: list[float] = []
    for cand in candidates:
        score_sum = 0.0
        for name in instance_names:
            res = _find_result(cand, name, stress=stress)
            if not (res and res.ok and res.objective is not None and math.isfinite(res.objective)):
                continue
            val = float(res.objective)
            best = per_inst_best[name]
            score_sum += _relative_score(val, best, per_inst_vals[name], is_min=is_min)
        totals.append(score_sum / len(instance_names))
    return totals


def _relative_score(val: float, best: float, all_vals: list[float], *, is_min: bool) -> float:
    if abs(val - best) <= 1e-9 * max(1.0, abs(best)):
        return 1.0
    if all(v > 0 for v in all_vals):
        ratio = (best / val) if is_min else (val / best)
        return max(0.0, min(1.0, ratio))
    gap = (val - best) if is_min else (best - val)
    scale = max(1.0, abs(best), max(abs(v) for v in all_vals))
    return 1.0 / (1.0 + max(0.0, gap) / scale)


def _compute_mean_time_share(
    cand: CandidateRecord,
    public_names: list[str],
    trusted_stress_names: list[str],
) -> float:
    shares: list[float] = []
    for name in public_names:
        res = _find_result(cand, name, stress=False)
        if res and res.ok:
            shares.append(min(1.0, max(0.0, res.wall_s) / max(1.0, float(res.time_limit_s))))
        else:
            shares.append(1.0)
    for name in trusted_stress_names:
        res = _find_result(cand, name, stress=True)
        if res and res.ok:
            shares.append(min(1.0, max(0.0, res.wall_s) / max(1.0, float(res.time_limit_s))))
        else:
            shares.append(1.0)
    return sum(shares) / len(shares) if shares else 1.0


def _find_result(cand: CandidateRecord, instance_name: str, *, stress: bool) -> InstanceResult | None:
    pool = cand.stress_results if stress else cand.public_results
    for res in pool:
        if res.instance == instance_name:
            return res
    return None


def _max_solution_bytes(results: list[InstanceResult]) -> int:
    max_bytes = 0
    for res in results:
        sol_path: Path | None = res.solution
        if sol_path and sol_path.is_file():
            max_bytes = max(max_bytes, sol_path.stat().st_size)
    return max_bytes

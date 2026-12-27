"""Domain-specialized prompts and robust code/JSON extractors for the FrontierOR agent."""

from __future__ import annotations

import json
import re
from typing import Any

from agent.evaluator import CandidateRecord
from agent.profiler import ProblemProfile, load_sample_instance_snippet
from frontieror import Environment, InstanceResult

# ruff: noqa: E501 - prompt templates intentionally contain long instructional lines

SYSTEM_OR_EXPERT = """\
You are a world-class Operations Research scientist and competitive optimization systems engineer \
competing in the FrontierOR Challenge.

You design mathematically tight, scalable, production-grade Python solvers that win on BOTH:
1. Primary metric: Solution quality (feasibility + objective value across hidden medium and large instances; ANY crash, timeout, OOM, schema violation, or infeasibility scores 0).
2. Tie-breaker: Average time share (`wall_s / time_limit_s`), so clean, fast anytime convergence is heavily rewarded.

Always think carefully about asymptotic complexity, memory footprint, numerical tolerances, sparse JSON output size, and strict deadline compliance.
"""

SANDBOX_HARD_RULES = """\
## Mandatory Sandbox & Engineering Rules (Violations Cause Immediate 0 Score)
1. **Runtime Environment**: Python {python_version}, **2 CPU cores**, **4 GB RAM**, no network, read-only code directory (use `tempfile` if temporary files are ever needed).
2. **Available Packages**: Python stdlib + `{packages}`. Commercial solvers (Gurobi, CPLEX, MOSEK, Xpress) are NOT installed.
3. **CRITICAL ABI RULE (NEVER VIOLATE)**: NEVER import both `highspy` and `ortools` in the same Python process — they ship incompatible `libhighs` shared libraries and crash with `ImportError: undefined symbol`. Pick ONE solver per process, OR use `ortools.linear_solver.pywraplp` (bundles HiGHS/SCIP safely with CP-SAT), OR isolate a secondary solver in a `subprocess`.
4. **Strict Time Limit & Anytime Safety**: Exceeding `time_limit_s` by even 0.01s scores 0. Record `t0 = time.monotonic()` immediately on entry, reserve a safety margin (`deadline = t0 + max(0.8, min(time_limit_s - 1.5, time_limit_s * 0.88))`), build a fast feasible fallback early, pass remaining time minus margin into any solver (`time_limit`), and cap threads at 2 (`setOptionValue("threads", 2)` for HiGHS; `num_workers = 2` for CP-SAT; `SetNumThreads(2)` for pywraplp).
5. **16 MB Output JSON Limit**: Output JSON must strictly match `solution_json_schema` (plain Python `dict`, `list`, `str`, `int`, `float`, no `NaN`/`Inf`) and stay well below 16 MB. For sparse decision-variable maps, omit zero entries whenever allowed by the schema and checker.
6. **Exact Objective Recomputation**: Recompute `"objective_value"` directly from your final projected decision variables using the exact problem/checker formula — never trust an unverified internal solver objective or scaled proxy.
7. **Entry Point Contract**: Define `def solve(instance: dict, time_limit_s: int) -> dict:`. Do NOT parse CLI args, read/write files, hard-code instance data, or include `if __name__ == "__main__":`.
8. **Hybrid Time-Budget Guard (CRITICAL)**: When combining an exact solver (HiGHS MIP / CP-SAT) with a fast heuristic/metaheuristic (ALNS / VND / LNS), NEVER skip the fast heuristic or give 100% of the deadline to MIP on medium/large instances. Unless the instance is trivially tiny, ALWAYS run a fast constructive + local-search phase first to secure a strong anytime incumbent (and warm-start the exact solver if supported), and cap the exact solver's time share (e.g., <=35-50% of remaining budget) so fast metaheuristic refinement is never starved.
"""

NO_CODE_PROMPT = (
    "Your previous response did not contain a valid fenced Python code block containing the required function. "
    "Return ONLY the complete Python program inside a single ```python ... ``` code block, with no extra explanation."
)


def sandbox_rules_block(env: Environment) -> str:
    return SANDBOX_HARD_RULES.format(
        python_version=env.python_version,
        packages=", ".join(env.packages),
    )


def plan_prompt(profile: ProblemProfile, env: Environment, num_strategies: int) -> str:
    return f"""\
{profile.to_markdown()}

{sandbox_rules_block(env)}

## Task: Strategic Problem Analysis & Diverse Algorithm Portfolio Plan
Analyze the mathematical structure, hidden-scale bottlenecks, edge cases (including checker rules if published), and design **{num_strategies} genuinely distinct algorithmic paradigms** to compete in our sandbox.

Guidelines for diversity:
- Strategy 1 should typically exploit exact/structured optimization (e.g., tightened MIP with preprocessing/symmetry breaking/cuts, Benders decomposition, column generation, CP-SAT, or DP/graph reduction) paired with an anytime fallback so large instances never time out.
- Strategy 2 should use a genuinely different paradigm (e.g., fast constructive + ALNS/ILS/VND/LNS metaheuristic, matheuristic, or specialized domain decomposition) that scales effortlessly to large instances and achieves low time share.
- If `num_strategies >= 3`, Strategy 3 should combine or target a complementary angle (e.g., hybrid heuristic warm-start + exact solver, alternative formulation, or CP-SAT vs HiGHS).

Return your plan inside a single ```json ... ``` block matching this exact structure:
```json
{{
  "problem_family": "short label, e.g. VRPTW / Two-Stage Stochastic FLP / Set Partitioning / Network Flow",
  "key_bottlenecks": ["list of critical scale, numerical, schema, or checker pitfalls"],
  "stress_scaling_hint": "how to scale the public instance into realistic medium/large stress instances while staying feasible",
  "strategies": [
    {{
      "name": "short_snake_case_name",
      "paradigm": "concise paradigm label",
      "solver_stack": "e.g. highspy only / ortools cp_model only / pure python + numpy",
      "design": "detailed algorithmic blueprint: formulation/representation, preprocessing, warm-start/anytime guarantee, complexity, and exact objective verification"
    }}
  ]
}}
```
"""


def implement_prompt(profile: ProblemProfile, env: Environment, strategy: dict[str, Any], plan_summary: str) -> str:
    return f"""\
{profile.to_markdown()}

{sandbox_rules_block(env)}

## Problem Analysis Context
{plan_summary}

## Your Assignment: Implement Strategy `{strategy["name"]}`
- **Paradigm**: {strategy.get("paradigm", "")}
- **Solver Stack**: {strategy.get("solver_stack", "")}
- **Detailed Design**:
{strategy.get("design", "")}

## Implementation Checklist
- Handle both tiny instances (fast exactness, low time share) and large hidden instances (anytime feasible solution well before `time_limit_s`, bounded memory < 4 GB).
- Strictly follow `solution_json_schema` and the published checker (if provided), including exact key types, index conventions (0-based vs 1-based), tie/tolerance rules, and exact `"objective_value"` recomputation.
- Guard against degenerate inputs (empty sets, disconnected components, tight capacities, zero demands, numerical floating-point drift like `1e-9`).
- Output ONLY the complete self-contained Python code inside a single ```python ... ``` block.
"""


def fix_prompt(
    *,
    strategy_name: str,
    code: str,
    static_issues: list[str],
    failures: list[InstanceResult],
) -> str:
    sections: list[str] = [f"Your candidate implementation for strategy `{strategy_name}` failed verification."]

    if static_issues:
        bullets = "\n".join(f"- {issue}" for issue in static_issues)
        sections.append(f"### Static Preflight Errors (Must Fix)\n{bullets}")

    if failures:
        fail_blocks: list[str] = []
        for res in failures:
            block = (
                f"- **Instance `{res.instance}`** | status=`{res.status}` | "
                f"time={res.wall_s:.2f}s / {res.time_limit_s}s\n"
                f"  Message: {res.message[:1200]}"
            )
            if res.log.strip():
                block += f"\n  Log tail:\n```text\n{res.log.strip()[-1200:]}\n```"
            fail_blocks.append(block)
        sections.append("### Execution / Checker Failures\n" + "\n\n".join(fail_blocks))

    sections.append(
        "### Previous Code\n```python\n"
        + code
        + "\n```\n\n"
        + "Diagnose the root cause carefully, fix ALL issues without breaking passing instances, and return the full "
        + "corrected Python code in a single ```python ... ``` block."
    )
    return "\n\n".join(sections)


def stress_generator_prompt(profile: ProblemProfile, stress_hint: str) -> str:
    snippet = load_sample_instance_snippet(profile, max_chars=5_000)
    return f"""\
# Problem: {profile.name} (`{profile.slug}`)
Objective: `{profile.objective}`

## Problem Statement
{profile.description[:6000]}

## Instance Schema
```json
{profile.instance_schema[:4000]}
```

## Smallest Public Instance Snippet
```json
{snippet}
```

## Published Checker (if available)
{profile.format_checker_section()[:5000]}

## Scaling Hint from Strategist
{stress_hint}

## Task: Write a Synthetic Stress-Test Instance Generator
Write a self-contained Python module defining:
```python
def generate_stress_instances(sample_instances: dict[str, dict]) -> list[tuple[str, dict]]:
    ...
```
Requirements:
1. Input `sample_instances` maps each public instance name to its parsed JSON dict.
2. Return a list of 2 `(name, instance_dict)` pairs: `("stress_medium", ...)` and `("stress_large", ...)`, deterministically seeded (`random.Random(42)`).
3. Both synthetic instances MUST strictly obey the instance schema (exact field names, types, index conventions, symmetry/triangle inequality if required) AND be **guaranteed feasible** (construct feasible baseline structure or generous enough capacities/windows so valid algorithms can always find feasible solutions).
4. Scale the problem dimensions realistically to expose exponential / unpruned formulations (e.g., 3x-10x larger than a tiny instance, while keeping each generated JSON under 2 MB and generation time under 3 seconds).
5. Use only the Python standard library and `numpy`. Do not read/write files.
6. Output ONLY a single ```python ... ``` code block.
"""


def stress_fix_prompt(generator_code: str, error_message: str) -> str:
    return f"""\
Your `generate_stress_instances` script failed with the following error:

```text
{error_message}
```

Previous code:
```python
{generator_code}
```

Fix the bug and return ONLY the complete corrected Python code in a single ```python ... ``` block.
"""


def evolve_prompt(
    *,
    profile: ProblemProfile,
    env: Environment,
    leaderboard_md: str,
    best_candidate: CandidateRecord,
    other_candidates: list[CandidateRecord],
    round_index: int,
    total_rounds: int,
) -> str:
    diagnosis = _build_evolution_diagnosis(best_candidate, other_candidates, profile.objective)

    alt_snippets: list[str] = []
    for cand in other_candidates[:2]:
        code_preview = cand.code if len(cand.code) <= 80_000 else cand.code[:80_000] + "\n# ... [truncated] ..."
        alt_snippets.append(
            f"### Alternative Candidate `{cand.candidate_id}` (strategy={cand.strategy_name}, "
            f"pub={cand.public_passed}/{cand.public_total}, stress={cand.stress_passed}/{cand.stress_total}, "
            f"pub_score={cand.public_score:.4f}, time_share={cand.mean_time_share:.3f})\n"
            f"```python\n{code_preview}\n```"
        )
    alt_block = "\n\n".join(alt_snippets) if alt_snippets else "(No other passing candidates to cross-pollinate.)"

    return f"""\
{profile.to_markdown()}

{sandbox_rules_block(env)}

## Evolution Round {round_index} / {total_rounds}

### Current Candidate Leaderboard
{leaderboard_md}

### Automated Performance Diagnosis & Target
{diagnosis}

### Current Best Candidate `{best_candidate.candidate_id}` (strategy=`{best_candidate.strategy_name}`)
```python
{best_candidate.code}
```

### Reference Alternative Candidate(s) for Idea Cross-Pollination
{alt_block}

## Task: Evolve a Strictly Stronger Algorithm
Produce a next-generation `solve(instance, time_limit_s)` that strictly improves over `{best_candidate.candidate_id}`:
- Preserve 100% pass rate on ALL public instances and ALL feasible stress instances.
- Directly address the diagnosed weaknesses above (e.g., fix any stress timeout/infeasibility, tighten MIP/LP formulation or cuts, combine the fast heuristic warm-start from one candidate with the exact/local-search optimizer of another, add stronger neighborhood moves/shaking, or cut wasted time share while improving objective quality).
- When hybridizing exact MIP/CP-SAT with a fast metaheuristic, NEVER skip the fast heuristic or starve it with 100% MIP budget on medium/large instances: keep a fast heuristic phase first and cap MIP's budget share so both medium and large scales improve simultaneously.
- Output ONLY the complete improved Python code inside a single ```python ... ``` block.
"""


def escalate_prompt(
    *,
    profile: ProblemProfile,
    env: Environment,
    leaderboard_md: str,
    recent_candidates: list[CandidateRecord],
) -> str:
    failure_summaries: list[str] = []
    for cand in recent_candidates[-3:]:
        lines = [f"#### Candidate `{cand.candidate_id}` (`{cand.strategy_name}`)"]
        if cand.static_issues:
            lines.append("Static issues: " + "; ".join(cand.static_issues))
        for res in cand.all_failures():
            lines.append(f"- `{res.instance}`: {res.status} ({res.wall_s:.1f}s/{res.time_limit_s}s) — {res.message[:500]}")
            if res.log.strip():
                lines.append(f"  Log tail: `{res.log.strip()[-300:]}`")
        failure_summaries.append("\n".join(lines))

    return f"""\
{profile.to_markdown()}

{sandbox_rules_block(env)}

## Escalation Mode: Previous Attempts Failed or Hit Scalability Limits

### Leaderboard So Far
{leaderboard_md}

### Root-Cause Failure Trace of Previous Attempts
{chr(10).join(failure_summaries)}

## Task: Design & Implement a Rock-Solid Breakthrough Solver
Carefully diagnose WHY the previous attempts failed (modeling mistake, checker constraint mismatch, index/schema error, timeout/OOM on large instances, or solver misuse) and write a clean, mathematically sound, high-performing `solve(instance, time_limit_s)` from first principles.
- Guarantee a valid feasible fallback quickly, then optimize aggressively within the safe deadline.
- Double-check every single constraint and the exact objective formula against the checker/description.
- Output ONLY the complete Python code in a single ```python ... ``` block.
"""


def extract_code(reply: str, *, required_symbol: str = "def solve") -> str | None:
    """Extract the most relevant Python code block from an LLM reply.

    Prefers the longest fenced Python block containing ``required_symbol`` so small illustrative snippets in prose
    never shadow the actual solver implementation.
    """
    py_blocks = [m.group(1).strip() for m in re.finditer(r"```(?:python|py)\s*\n(.*?)```", reply, re.DOTALL | re.IGNORECASE)]
    generic_blocks = [m.group(1).strip() for m in re.finditer(r"```\s*\n(.*?)```", reply, re.DOTALL)]
    candidates = py_blocks or generic_blocks
    if not candidates:
        return None

    matching = [block for block in candidates if required_symbol in block]
    if matching:
        return max(matching, key=len)
    return max(candidates, key=len)


def extract_json_object(reply: str) -> dict[str, Any] | None:
    """Extract a JSON object from a fenced ```json block or outermost braces."""
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", reply, re.DOTALL | re.IGNORECASE)
    for block in fenced:
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    start = reply.find("{")
    end = reply.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(reply[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _build_evolution_diagnosis(
    best: CandidateRecord,
    others: list[CandidateRecord],
    objective: str,
) -> str:
    notes: list[str] = []
    stress_fails = [r for r in best.stress_results if not r.ok]
    if stress_fails:
        details = "; ".join(f"{r.instance}: {r.status} ({r.message[:200]})" for r in stress_fails)
        notes.append(f"- **HIGH PRIORITY (Scalability/Stress Failure)**: Current best failed stress test(s): {details}")

    slow_runs = [r for r in (*best.public_results, *best.stress_results) if r.ok and r.wall_s > 0.6 * r.time_limit_s]
    if slow_runs:
        details = "; ".join(f"{r.instance}: {r.wall_s:.1f}s/{r.time_limit_s}s" for r in slow_runs)
        notes.append(
            f"- **Time Share Pressure**: Runs using >60% of budget: {details}. Tighten speed or add early termination."
        )

    if best.max_json_bytes >= 8 * 1024 * 1024:
        mb = best.max_json_bytes / (1024 * 1024)
        notes.append(f"- **JSON Size Risk**: Output reached {mb:.1f} MB (sandbox hard limit 16 MB). Ensure sparse output.")

    # Check if any alternative candidate beat `best` on at least one instance!
    is_min = objective.strip().lower().startswith("min")
    for other in others:
        for res in (*other.public_results, *other.stress_results):
            if not (res.ok and res.objective is not None):
                continue
            best_res = next(
                (r for r in (*best.public_results, *best.stress_results) if r.instance == res.instance and r.ok),
                None,
            )
            if best_res is None or best_res.objective is None:
                continue
            better = (res.objective < best_res.objective - 1e-6) if is_min else (res.objective > best_res.objective + 1e-6)
            if better:
                notes.append(
                    f"- **Cross-Pollination Opportunity**: `{other.candidate_id}` ({other.strategy_name}) achieved better "
                    f"objective on `{res.instance}` ({res.objective:g} vs {best_res.objective:g})! Combine their strengths."
                )

    if not notes:
        notes.append(
            f"- All evaluated instances currently pass (mean time share = {best.mean_time_share:.3f}). "
            f"Focus on: (1) improving `{objective}` objective quality via tighter formulation/cuts, better warm-start, "
            f"or stronger local search / ALNS neighborhoods; (2) cutting unnecessary runtime overhead for better time share; "
            f"(3) ensuring graceful scaling to 5x larger hidden instances."
        )
    return "\n".join(notes)

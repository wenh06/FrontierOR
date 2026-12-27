"""Offline unit tests for the multi-stage FrontierOR agent framework."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.evaluator import CandidateRecord, format_leaderboard, score_and_rank, static_preflight_check
from agent.llm import LLMMessage, LLMResponse, LLMTruncatedError, MockLLMClient
from agent.main import find_algorithm
from agent.profiler import profile_problem
from agent.prompts import extract_code, extract_json_object
from agent.stress import execute_stress_generator
from frontieror import Environment, Instance, InstanceResult, Problem, Report


def _make_problem(tmp_path: Path, *, with_large: bool = False) -> Problem:
    inst_dir = tmp_path / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)

    tiny_path = inst_dir / "tiny_instance.json"
    tiny_path.write_text(json.dumps({"n": 4, "weights": [2, 3, 4, 5], "capacity": 7}), encoding="utf-8")
    instances = [Instance(name="tiny_instance", path=tiny_path, time_limit_s=10)]

    if with_large:
        large_path = inst_dir / "large_instance_1.json"
        large_path.write_text(json.dumps({"n": 500, "weights": list(range(1, 501)), "capacity": 2000}), encoding="utf-8")
        instances.append(Instance(name="large_instance_1", path=large_path, time_limit_s=30))

    checker_path = tmp_path / "checker" / "feasibility_check.py"
    checker_path.parent.mkdir(parents=True, exist_ok=True)
    checker_path.write_text("def check(inst, sol): return True, sol['objective_value']\n", encoding="utf-8")

    return Problem(
        slug="demo_knapsack",
        name="Demo Optimization Problem",
        objective="minimize",
        description="Minimize total cost subject to capacity.",
        instance_schema='{"n": 4, "weights": [2, 3], "capacity": 7}',
        solution_schema='{"objective_value": 10, "chosen": [0, 1]}',
        solution_json_schema='{"type": "object", "required": ["objective_value", "chosen"]}',
        instances=instances,
        checker=checker_path,
    )


@dataclass
class _FakeTools:
    """In-memory stand-in for frontieror.Tools used by offline agent tests."""

    problem: Problem
    runs_dir: Path
    evaluator: Any
    environment: Environment = field(default_factory=lambda: Environment("3.14", ["numpy", "highspy", "ortools"]))
    logs: list[str] = field(default_factory=list)
    saved_codes: list[str] = field(default_factory=list)

    def test(self, code: str, instances=None, add_data_loader: bool = True) -> Report:
        return self.evaluator(code)

    def save(self, code: str, add_data_loader: bool = True) -> Path:
        self.saved_codes.append(code)
        out = self.runs_dir / "saved_solve.py"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(code, encoding="utf-8")
        return out

    def log_file(self, name: str, text: str) -> Path:
        out = self.runs_dir / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        return out

    def log(self, message: str) -> None:
        self.logs.append(message)


def test_profiler_detects_tiny_vs_large_and_reads_checker(tmp_path: Path) -> None:
    tiny_prob = _make_problem(tmp_path / "p_tiny", with_large=False)
    prof_tiny = profile_problem(tiny_prob)
    assert prof_tiny.has_large_public is False
    assert prof_tiny.checker_source is not None
    assert "def check" in prof_tiny.checker_source
    assert "TINY-ONLY" in prof_tiny.to_markdown()

    large_prob = _make_problem(tmp_path / "p_large", with_large=True)
    prof_large = profile_problem(large_prob)
    assert prof_large.has_large_public is True
    assert "large_instance_1" in prof_large.to_markdown()


def test_static_preflight_guards() -> None:
    good = (
        "import highspy\nimport subprocess\nSUB = 'import ortools'\n"
        "def solve(instance, time_limit_s):\n    return {'objective_value': 0}\n"
    )
    assert static_preflight_check(good) == []

    abi_crash = "import highspy\nfrom ortools.sat.python import cp_model\ndef solve(i, t): return {}\n"
    issues = static_preflight_check(abi_crash)
    assert any("ABI" in msg for msg in issues)

    commercial_and_main = "import gurobipy\ndef helper(): pass\nif __name__ == '__main__':\n    pass\n"
    issues2 = static_preflight_check(commercial_and_main)
    assert any("Missing top-level function" in msg for msg in issues2)
    assert any("gurobipy" in msg for msg in issues2)
    assert any("__main__" in msg for msg in issues2)

    assert any("SyntaxError" in msg for msg in static_preflight_check("def solve(:\n"))

    silent_name_err = (
        "def solve(instance, time_limit_s):\n"
        "    try:\n"
        "        return missing_var\n"
        "    except Exception:\n"
        "        return {'objective_value': 0}\n"
    )
    issues3 = static_preflight_check(silent_name_err)
    assert any("missing_var" in msg for msg in issues3)


def test_extract_code_prefers_longest_block_with_solve() -> None:
    reply = (
        "Quick example:\n```python\nx = 1\n```\n"
        "Full solver:\n```python\ndef solve(instance, time_limit_s):\n    return {'objective_value': 42}\n```\n"
    )
    code = extract_code(reply)
    assert code is not None
    assert "return {'objective_value': 42}" in code

    plan = extract_json_object('Here is the plan:\n```json\n{"strategies": [{"name": "a"}]}\n```')
    assert plan == {"strategies": [{"name": "a"}]}


def test_score_and_rank_with_stress_consensus_guard() -> None:
    # Candidate A passes public (obj=100) and stress_good (obj=500), fails buggy stress_bad (infeasible).
    # Candidate B passes public (obj=90) but times out on stress_good, also fails stress_bad (infeasible).
    # Because A survived stress_good while B timed out, A MUST rank above B!
    cand_a = CandidateRecord(
        candidate_id="c01",
        strategy_name="decomp",
        stage="init_1",
        code="a",
        public_results=[InstanceResult("tiny", "ok", "", 0.5, 10, 100.0)],
        stress_results=[
            InstanceResult("stress_good", "ok", "", 4.0, 20, 500.0),
            InstanceResult("stress_bad", "infeasible", "bad synth", 0.1, 20, None),
        ],
    )
    cand_b = CandidateRecord(
        candidate_id="c02",
        strategy_name="naive_mip",
        stage="init_2",
        code="b",
        public_results=[InstanceResult("tiny", "ok", "", 0.2, 10, 90.0)],
        stress_results=[
            InstanceResult("stress_good", "timeout", "exceeded 20s", 20.0, 20, None),
            InstanceResult("stress_bad", "infeasible", "bad synth", 0.1, 20, None),
        ],
    )
    ranked = score_and_rank([cand_b, cand_a], objective="minimize")
    assert ranked[0].candidate_id == "c01"
    assert ranked[0].stress_score == 1.0  # stress_bad ignored by Consensus Guard
    assert ranked[1].stress_score == 0.0
    board = format_leaderboard(ranked, "minimize")
    assert "c01" in board and "c02" in board


def test_execute_stress_generator_runs_and_writes_json(tmp_path: Path) -> None:
    prob = _make_problem(tmp_path, with_large=False)
    tools = _FakeTools(problem=prob, runs_dir=tmp_path / "runs", evaluator=lambda _: Report([]))

    gen_code = """
import random

def generate_stress_instances(sample_instances):
    rng = random.Random(42)
    base = next(iter(sample_instances.values()))
    med = {"n": 20, "weights": [rng.randint(1, 10) for _ in range(20)], "capacity": 50}
    big = {"n": 60, "weights": [rng.randint(1, 10) for _ in range(60)], "capacity": 150}
    return [("stress_medium", med), ("stress_large", big)]
"""
    instances, err = execute_stress_generator(
        generator_code=gen_code,
        problem=prob,
        tools=tools,
        stress_time_limit_s=15,
    )
    assert err is None
    assert [i.name for i in instances] == ["stress_medium", "stress_large"]
    assert all(i.path.is_file() and i.time_limit_s == 15 for i in instances)


def test_find_algorithm_end_to_end_repair_and_evolution(tmp_path: Path) -> None:
    prob = _make_problem(tmp_path, with_large=True)

    # Evaluator maps marker comments in generated code to objective values.
    def fake_eval(code: str) -> Report:
        if "OBJ=100" in code:
            return Report(
                [
                    InstanceResult("tiny_instance", "ok", "", 1.0, 10, 100.0),
                    InstanceResult("large_instance_1", "ok", "", 10.0, 30, 1000.0),
                ]
            )
        if "OBJ=80" in code:
            return Report(
                [
                    InstanceResult("tiny_instance", "ok", "", 0.8, 10, 80.0),
                    InstanceResult("large_instance_1", "ok", "", 8.0, 30, 800.0),
                ]
            )
        if "OBJ=60" in code:
            return Report(
                [
                    InstanceResult("tiny_instance", "ok", "", 0.4, 10, 60.0),
                    InstanceResult("large_instance_1", "ok", "", 5.0, 30, 600.0),
                ]
            )
        return Report(
            [
                InstanceResult("tiny_instance", "infeasible", "violated cap", 0.2, 10, None),
                InstanceResult("large_instance_1", "crash", "boom", 0.1, 30, None),
            ]
        )

    tools = _FakeTools(problem=prob, runs_dir=tmp_path / "runs", evaluator=fake_eval)

    plan_json = json.dumps(
        {
            "problem_family": "Demo",
            "key_bottlenecks": ["Scale"],
            "stress_scaling_hint": "Scale n",
            "strategies": [
                {"name": "mip_exact", "paradigm": "MIP", "solver_stack": "highspy", "design": "MIP"},
                {"name": "alns_fast", "paradigm": "ALNS", "solver_stack": "numpy", "design": "ALNS"},
            ],
        }
    )

    planner = MockLLMClient([f"```json\n{plan_json}\n```"])
    coder = MockLLMClient(
        [
            # Strategy 1 try 1: triggers ABI static preflight rejection!
            "```python\nimport highspy\nimport ortools\ndef solve(i, t): return {'objective_value': 0}\n```",
            # Strategy 1 try 2: fixed, passes with OBJ=100
            "```python\n# OBJ=100\ndef solve(instance, time_limit_s):\n    return {'objective_value': 100}\n```",
            # Strategy 2 try 1: passes with OBJ=80 (becomes new best)
            "```python\n# OBJ=80\ndef solve(instance, time_limit_s):\n    return {'objective_value': 80}\n```",
            # Evolution round 1: improves to OBJ=60 (becomes final best)
            "```python\n# OBJ=60\ndef solve(instance, time_limit_s):\n    return {'objective_value': 60}\n```",
        ]
    )

    settings = {
        "workflow": {
            "num_strategies": 2,
            "parallel_strategies": False,
            "max_fix_attempts": 2,
            "evolution_rounds": 1,
            "stress_mode": "off",
            "escalate_on_failure": True,
        }
    }
    find_algorithm(prob, tools, settings, role_clients={"planner": planner, "coder": coder})

    assert tools.saved_codes
    assert "OBJ=60" in tools.saved_codes[-1]
    assert (tools.runs_dir / "summary.json").is_file()
    assert (tools.runs_dir / "leaderboard.md").is_file()
    summary = json.loads((tools.runs_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["saved_candidate_id"] == "c04"


def test_find_algorithm_parallel_strategies(tmp_path: Path) -> None:
    prob = _make_problem(tmp_path, with_large=True)

    def fake_eval(code: str) -> Report:
        if "PAR=1" in code:
            return Report(
                [
                    InstanceResult("tiny_instance", "ok", "", 0.5, 10, 90.0),
                    InstanceResult("large_instance_1", "ok", "", 4.0, 30, 900.0),
                ]
            )
        return Report(
            [
                InstanceResult("tiny_instance", "ok", "", 0.4, 10, 70.0),
                InstanceResult("large_instance_1", "ok", "", 3.0, 30, 700.0),
            ]
        )

    tools = _FakeTools(problem=prob, runs_dir=tmp_path / "runs", evaluator=fake_eval)

    class _ParallelCoder:
        def chat(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
            text = messages[-1].content
            if "strat_a" in text:
                return LLMResponse(content="```python\n# PAR=1\ndef solve(i, t): return {'objective_value': 90}\n```")
            return LLMResponse(content="```python\n# PAR=2\ndef solve(i, t): return {'objective_value': 70}\n```")

    plan_json = json.dumps(
        {
            "strategies": [
                {"name": "strat_a", "paradigm": "A", "solver_stack": "highspy", "design": "A"},
                {"name": "strat_b", "paradigm": "B", "solver_stack": "numpy", "design": "B"},
            ]
        }
    )
    find_algorithm(
        prob,
        tools,
        {"workflow": {"num_strategies": 2, "parallel_strategies": True, "evolution_rounds": 0, "stress_mode": "off"}},
        role_clients={"planner": MockLLMClient([f"```json\n{plan_json}\n```"]), "coder": _ParallelCoder()},
    )

    summary = json.loads((tools.runs_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_candidates_evaluated"] == 2
    assert {c["candidate_id"] for c in summary["leaderboard"]} == {"c01", "c02"}
    assert "PAR=2" in tools.saved_codes[-1]


def test_find_algorithm_escalates_and_recovers_from_truncation(tmp_path: Path) -> None:
    prob = _make_problem(tmp_path, with_large=True)

    def fake_eval(code: str) -> Report:
        if "RESCUED" in code:
            return Report(
                [
                    InstanceResult("tiny_instance", "ok", "", 0.3, 10, 50.0),
                    InstanceResult("large_instance_1", "ok", "", 2.0, 30, 500.0),
                ]
            )
        return Report(
            [
                InstanceResult("tiny_instance", "infeasible", "wrong", 0.1, 10, None),
                InstanceResult("large_instance_1", "timeout", "slow", 30.0, 30, None),
            ]
        )

    tools = _FakeTools(problem=prob, runs_dir=tmp_path / "runs", evaluator=fake_eval)

    class _TruncatingOnceClient:
        def __init__(self) -> None:
            self.efforts: list[str | None] = []

        def chat(self, messages: list[LLMMessage], *, reasoning_effort: str | None = None, **kwargs: Any) -> LLMResponse:
            self.efforts.append(reasoning_effort)
            if len(self.efforts) == 1:
                raise LLMTruncatedError("truncated", reason="max_output_tokens", reasoning_tokens=131072)
            return LLMResponse(
                content="```python\n# RESCUED\ndef solve(instance, time_limit_s):\n    return {'objective_value': 50}\n```",
                provider="deepseek_pro",
                model="deepseek-v4-pro",
            )

    escalator = _TruncatingOnceClient()
    planner = MockLLMClient(
        ['```json\n{"strategies": [{"name": "s1", "paradigm": "p", "solver_stack": "x", "design": "d"}]}\n```']
    )
    coder = MockLLMClient(
        [
            "```python\ndef solve(i, t): return {'objective_value': 999}\n```",
            "```python\ndef solve(i, t): return {'objective_value': 998}\n```",
        ]
    )

    settings = {
        "workflow": {
            "num_strategies": 1,
            "max_fix_attempts": 1,
            "evolution_rounds": 0,
            "stress_mode": "off",
            "escalate_on_failure": True,
        }
    }
    find_algorithm(
        prob,
        tools,
        settings,
        role_clients={"planner": planner, "coder": coder, "escalate": escalator},
    )

    assert escalator.efforts == [None, "high"]
    assert tools.saved_codes and "RESCUED" in tools.saved_codes[-1]


def test_find_algorithm_seed_code_prevents_regression(tmp_path: Path) -> None:
    prob = _make_problem(tmp_path, with_large=True)

    def fake_eval(code: str) -> Report:
        if "BASELINE_STRONG" in code:
            return Report(
                [
                    InstanceResult("tiny_instance", "ok", "", 0.2, 10, 50.0),
                    InstanceResult("large_instance_1", "ok", "", 1.5, 30, 500.0),
                ]
            )
        return Report(
            [
                InstanceResult("tiny_instance", "ok", "", 0.5, 10, 80.0),
                InstanceResult("large_instance_1", "ok", "", 4.0, 30, 800.0),
            ]
        )

    tools = _FakeTools(problem=prob, runs_dir=tmp_path / "runs", evaluator=fake_eval)
    seed_with_main = (
        "# BASELINE_STRONG\n"
        "def solve(instance, time_limit_s):\n"
        "    return {'objective_value': 50}\n\n"
        "if __name__ == '__main__':\n"
        "    pass\n"
    )
    planner = MockLLMClient(
        ['```json\n{"strategies": [{"name": "s1", "paradigm": "p", "solver_stack": "x", "design": "d"}]}\n```']
    )
    coder = MockLLMClient(["```python\ndef solve(instance, time_limit_s): return {'objective_value': 80}\n```"])

    find_algorithm(
        prob,
        tools,
        {"workflow": {"num_strategies": 1, "max_fix_attempts": 0, "evolution_rounds": 0, "stress_mode": "off"}},
        role_clients={"planner": planner, "coder": coder},
        seed_code=seed_with_main,
    )

    summary = json.loads((tools.runs_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["saved_candidate_id"] == "c00"
    assert not tools.saved_codes  # Baseline won, so weaker candidate never overwrote it!

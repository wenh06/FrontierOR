"""Autonomous multi-stage OR algorithm discovery agent for the FrontierOR Challenge.

Pipeline per problem (`find_algorithm(problem, tools, settings)`):
  0. Problem & Data Profiling (pure Python, zero LLM cost)
  1. Strategic Planning: design K genuinely diverse OR paradigms
  2. Adaptive Synthetic Stress-Test Generation (auto-enabled for tiny-only problems)
  3. Multi-Paradigm Portfolio Build & Targeted Repair
  3.5 Optional Escalation Rescue (`role="escalate"`, e.g. deepseek-v4-pro) if stuck
  4. Competition-Aligned Evolutionary Optimization & Cross-Pollination
  5. Final Selection, Incremental Save, and Structured Audit Summary
"""

from __future__ import annotations

import ast
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from agent import prompts
from agent.evaluator import CandidateRecord, _is_main_guard, evaluate_candidate, format_leaderboard, score_and_rank
from agent.llm import LLMClient, LLMMessage, LLMResponse, LLMTruncatedError, UsageTracker, build_role_client
from agent.profiler import ProblemProfile, profile_problem
from agent.stress import execute_stress_generator
from frontieror import Instance, Problem, Tools


def find_algorithm(
    problem: Problem,
    tools: Tools,
    settings: dict[str, Any],
    *,
    role_clients: dict[str, LLMClient] | None = None,
    seed_code: str | None = None,
) -> None:
    """Discover, stress-test, evolve, and save the best algorithm for one FrontierOR problem.

    Args:
        problem: Problem statement, schemas, public instances, and optional checker.
        tools: Toolkit execution/logging/save interface.
        settings: The `[agent]` table from `frontieror.toml`.
        role_clients: Optional injected LLM clients keyed by role (used by offline tests).
        seed_code: Optional existing solver code evaluated as `c00` baseline for zero-regression upgrades
            and cross-pollination (unused during cold-start Stage 2 runs).
    """
    t_start = time.monotonic()
    cfg = _WorkflowConfig.from_settings(settings)
    tracker = UsageTracker()
    clients = _init_clients(settings, tracker=tracker, injected=role_clients)

    try:
        _run_pipeline(
            problem=problem,
            tools=tools,
            cfg=cfg,
            clients=clients,
            tracker=tracker,
            t_start=t_start,
            seed_code=seed_code,
        )
    finally:
        if role_clients is None:
            for client in clients.values():
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    close_fn()


class _WorkflowConfig:
    """Typed workflow knobs parsed from `[agent]` in `frontieror.toml`."""

    def __init__(
        self,
        *,
        num_strategies: int = 2,
        parallel_strategies: bool = True,
        max_fix_attempts: int = 3,
        evolution_rounds: int = 2,
        stress_mode: str = "auto",
        stress_time_limit_s: int = 20,
        stress_max_instances: int = 2,
        escalate_on_failure: bool = True,
        problem_budget_s: float = 2400.0,
    ) -> None:
        self.num_strategies = max(1, num_strategies)
        self.parallel_strategies = parallel_strategies
        self.max_fix_attempts = max(0, max_fix_attempts)
        self.evolution_rounds = max(0, evolution_rounds)
        self.stress_mode = stress_mode.strip().lower()
        self.stress_time_limit_s = max(5, stress_time_limit_s)
        self.stress_max_instances = max(1, stress_max_instances)
        self.escalate_on_failure = escalate_on_failure
        self.problem_budget_s = max(30.0, problem_budget_s)

    @classmethod
    def from_settings(cls, settings: dict[str, Any]) -> _WorkflowConfig:
        workflow = settings.get("workflow") if isinstance(settings.get("workflow"), dict) else {}

        def _get(key: str, default: Any) -> Any:
            if key in workflow:
                return workflow[key]
            if key in settings:
                return settings[key]
            return default

        return cls(
            num_strategies=int(_get("num_strategies", 2)),
            parallel_strategies=bool(_get("parallel_strategies", True)),
            max_fix_attempts=int(_get("max_fix_attempts", _get("max_attempts", 3))),
            evolution_rounds=int(_get("evolution_rounds", 2)),
            stress_mode=str(_get("stress_mode", "auto")),
            stress_time_limit_s=int(_get("stress_time_limit_s", 20)),
            stress_max_instances=int(_get("stress_max_instances", 2)),
            escalate_on_failure=bool(_get("escalate_on_failure", True)),
            problem_budget_s=float(_get("problem_budget_s", 2400.0)),
        )


def _init_clients(
    settings: dict[str, Any],
    *,
    tracker: UsageTracker,
    injected: dict[str, LLMClient] | None,
) -> dict[str, LLMClient]:
    if injected is not None:
        return dict(injected)

    clients: dict[str, LLMClient] = {}
    for role in ("planner", "coder", "escalate"):
        try:
            clients[role] = build_role_client(settings, role=role, tracker=tracker)
        except Exception:
            if role == "escalate":
                continue
            raise
    return clients


def _run_pipeline(
    *,
    problem: Problem,
    tools: Tools,
    cfg: _WorkflowConfig,
    clients: dict[str, LLMClient],
    tracker: UsageTracker,
    t_start: float,
    seed_code: str | None = None,
) -> None:
    def budget_left() -> float:
        return cfg.problem_budget_s - (time.monotonic() - t_start)

    # ------------------------------------------------------------------
    # Stage 0: Pure-Python Problem & Data Profiling
    # ------------------------------------------------------------------
    profile = profile_problem(problem)
    tools.log_file("profile.md", profile.to_markdown())
    tools.log(
        f"profiled problem ({profile.objective}, {len(profile.instances)} public instance(s), "
        f"has_large_public={profile.has_large_public}, checker={bool(profile.checker_source)})"
    )

    # ------------------------------------------------------------------
    # Stage 1: Strategic Multi-Paradigm Planning
    # ------------------------------------------------------------------
    plan = _stage_plan(profile=profile, tools=tools, client=clients["planner"], num_strategies=cfg.num_strategies)
    strategies = plan["strategies"][: cfg.num_strategies]
    plan_summary = _format_plan_summary(plan)
    tools.log_file("plan.json", json.dumps(plan, indent=2, ensure_ascii=False))
    tools.log("planned strategies: " + ", ".join(s["name"] for s in strategies))

    # ------------------------------------------------------------------
    # Stage 2: Adaptive Synthetic Stress-Test Generation
    # ------------------------------------------------------------------
    stress_instances: list[Instance] = []
    should_stress = _should_run_stress(cfg, profile, tools)
    if should_stress and budget_left() > 60:
        stress_instances = _stage_generate_stress(
            profile=profile,
            problem=problem,
            tools=tools,
            client=clients["coder"],
            stress_hint=str(plan.get("stress_scaling_hint", "")),
            cfg=cfg,
        )
        if stress_instances:
            tools.log(
                f"generated {len(stress_instances)} synthetic stress instance(s): "
                + ", ".join(i.name for i in stress_instances)
            )
        else:
            tools.log("synthetic stress generation skipped/failed; proceeding with public instances only")

    # ------------------------------------------------------------------
    # Stage 3: Multi-Paradigm Portfolio Build & Repair (parallel LLM gen)
    # ------------------------------------------------------------------
    pool: list[CandidateRecord] = []
    saved_best_id: str | None = None
    seq = 0
    state_lock = threading.Lock()
    eval_lock = threading.Lock()

    if seed_code and seed_code.strip():
        clean_seed = _strip_data_loader(seed_code)
        tools.log("evaluating existing baseline solver as c00 on public + stress instances")
        with eval_lock:
            seed_rec = evaluate_candidate(
                candidate_id="c00",
                strategy_name="existing_baseline",
                stage="seed",
                code=clean_seed,
                tools=tools,
                problem=problem,
                stress_instances=stress_instances,
            )
        pool.append(seed_rec)
        score_and_rank(pool, profile.objective)
        if seed_rec.public_passed > 0:
            saved_best_id = "c00"
        tools.log(
            f"c00 (existing_baseline): public {seed_rec.public_passed}/{seed_rec.public_total}"
            + (f", stress {seed_rec.stress_passed}/{seed_rec.stress_total}" if seed_rec.stress_total else "")
            + (f", pub_objs={seed_rec.public_objectives}" if seed_rec.public_objectives else "")
            + (f", stress_objs={seed_rec.stress_objectives}" if seed_rec.stress_objectives else "")
        )

    def next_candidate_id() -> str:
        nonlocal seq
        with state_lock:
            seq += 1
            return f"c{seq:02d}"

    def register_and_maybe_save(record: CandidateRecord) -> list[CandidateRecord]:
        nonlocal saved_best_id
        with state_lock:
            pool.append(record)
            ranked = score_and_rank(pool, profile.objective)
            top = ranked[0]
            if top.public_passed > 0 and top.candidate_id != saved_best_id:
                tools.save(top.code)
                saved_best_id = top.candidate_id
                tools.log(
                    f"new best saved -> {top.candidate_id} ({top.strategy_name}, "
                    f"pub={top.public_passed}/{top.public_total}, stress={top.stress_passed}/{top.stress_total}, "
                    f"pub_score={top.public_score:.4f}, stress_score={top.stress_score:.4f}, "
                    f"time_share={top.mean_time_share:.3f})"
                )
            return ranked

    def _run_one_strategy(idx_and_strat: tuple[int, dict[str, Any]]) -> CandidateRecord:
        idx, strategy = idx_and_strat
        built = _build_strategy_candidate(
            next_id_fn=next_candidate_id,
            strategy=strategy,
            stage=f"init_{idx}",
            profile=profile,
            problem=problem,
            tools=tools,
            client=clients["coder"],
            plan_summary=plan_summary,
            stress_instances=stress_instances,
            max_fix_attempts=cfg.max_fix_attempts,
            budget_left_fn=budget_left,
            register_fn=register_and_maybe_save,
            eval_lock=eval_lock,
        )
        tools.log(
            f"strategy '{strategy['name']}' finished: best attempt {built.candidate_id} "
            f"(pub={built.public_passed}/{built.public_total}, stress={built.stress_passed}/{built.stress_total})"
        )
        return built

    indexed_strategies = list(enumerate(strategies, start=1))
    if cfg.parallel_strategies and len(indexed_strategies) > 1:
        tools.log(f"building {len(indexed_strategies)} initial strategies in parallel")
        with ThreadPoolExecutor(max_workers=len(indexed_strategies)) as executor:
            list(executor.map(_run_one_strategy, indexed_strategies))
    else:
        for item in indexed_strategies:
            if budget_left() <= 30 and any(c.all_public_passed for c in pool):
                tools.log("stopping initial portfolio early to conserve problem time budget")
                break
            _run_one_strategy(item)

    ranked = score_and_rank(pool, profile.objective)

    # ------------------------------------------------------------------
    # Stage 3.5: Escalation Rescue (only if stuck & escalate client available)
    # ------------------------------------------------------------------
    needs_rescue = not ranked or not ranked[0].all_public_passed
    if (
        not needs_rescue
        and stress_instances
        and not any(c.stress_passed > 0 for c in ranked)
        and any(r.status in {"timeout", "too_large"} for c in ranked for r in c.stress_results)
    ):
        # All public instances passed, yet zero candidates survived any synthetic stress test due to scaling limits.
        needs_rescue = True

    if needs_rescue and cfg.escalate_on_failure and "escalate" in clients and budget_left() > 45:
        tools.log("escalating to heavy tier (`escalate` role) to rescue failing/non-scaling solutions")
        _stage_escalate(
            next_id_fn=next_candidate_id,
            profile=profile,
            problem=problem,
            tools=tools,
            client=clients["escalate"],
            ranked=ranked,
            stress_instances=stress_instances,
            max_fix_attempts=min(2, cfg.max_fix_attempts),
            budget_left_fn=budget_left,
            register_fn=register_and_maybe_save,
            eval_lock=eval_lock,
        )
        ranked = score_and_rank(pool, profile.objective)

    # ------------------------------------------------------------------
    # Stage 4: Evolutionary Optimization & Cross-Pollination
    # ------------------------------------------------------------------
    for evo_round in range(1, cfg.evolution_rounds + 1):
        if not ranked or not ranked[0].all_public_passed:
            break
        if budget_left() <= 45:
            tools.log("skipping remaining evolution rounds due to problem time budget")
            break

        best = ranked[0]
        others = [c for c in ranked[1:] if c.all_public_passed]
        leaderboard_md = format_leaderboard(ranked, profile.objective)
        tools.log(f"evolution round {evo_round}/{cfg.evolution_rounds} starting from {best.candidate_id}")

        prompt_text = prompts.evolve_prompt(
            profile=profile,
            env=tools.environment,
            leaderboard_md=leaderboard_md,
            best_candidate=best,
            other_candidates=others,
            round_index=evo_round,
            total_rounds=cfg.evolution_rounds,
        )
        _run_generate_and_repair(
            next_id_fn=next_candidate_id,
            strategy_name=f"evolve_r{evo_round}",
            stage=f"evolve_{evo_round}",
            parent_id=best.candidate_id,
            initial_prompt=prompt_text,
            problem=problem,
            tools=tools,
            client=clients["coder"],
            stress_instances=stress_instances,
            max_fix_attempts=min(2, cfg.max_fix_attempts),
            budget_left_fn=budget_left,
            register_fn=register_and_maybe_save,
            eval_lock=eval_lock,
        )
        ranked = score_and_rank(pool, profile.objective)

    # ------------------------------------------------------------------
    # Stage 5: Finalize, Persist Summary & Leaderboard
    # ------------------------------------------------------------------
    ranked = score_and_rank(pool, profile.objective)
    leaderboard_md = format_leaderboard(ranked, profile.objective)
    tools.log_file("leaderboard.md", leaderboard_md)

    elapsed_s = round(time.monotonic() - t_start, 2)
    best_final = ranked[0] if ranked else None
    if best_final and best_final.public_passed > 0 and best_final.candidate_id != saved_best_id:
        tools.save(best_final.code)
        saved_best_id = best_final.candidate_id

    summary = {
        "problem": problem.slug,
        "objective": profile.objective,
        "elapsed_s": elapsed_s,
        "stress_instances": [i.name for i in stress_instances],
        "saved_candidate_id": saved_best_id,
        "total_candidates_evaluated": len(pool),
        "usage": tracker.summary(),
        "leaderboard": [c.to_summary_dict() for c in ranked],
    }
    tools.log_file("summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    tools.log(f"completed in {elapsed_s}s | evaluated={len(pool)} | saved={saved_best_id} | usage={tracker.summary()}")


def _stage_plan(
    *,
    profile: ProblemProfile,
    tools: Tools,
    client: LLMClient,
    num_strategies: int,
) -> dict[str, Any]:
    messages = [
        LLMMessage(role="system", content=prompts.SYSTEM_OR_EXPERT),
        LLMMessage(role="user", content=prompts.plan_prompt(profile, tools.environment, num_strategies)),
    ]
    try:
        resp = _call_llm_safe(client, messages, tools=tools, tag="plan")
        tools.log_file("reply_plan.md", resp.content)
        parsed = prompts.extract_json_object(resp.content)
        if parsed and isinstance(parsed.get("strategies"), list) and parsed["strategies"]:
            cleaned = []
            for idx, item in enumerate(parsed["strategies"], start=1):
                if not isinstance(item, dict):
                    continue
                cleaned.append(
                    {
                        "name": str(item.get("name") or f"strategy_{idx}"),
                        "paradigm": str(item.get("paradigm") or "general_or"),
                        "solver_stack": str(item.get("solver_stack") or "highspy or numpy"),
                        "design": str(item.get("design") or "Solve accurately within time limit."),
                    }
                )
            if cleaned:
                parsed["strategies"] = cleaned
                return parsed
    except Exception as exc:
        tools.log(f"planner failed ({exc}); falling back to default 2-paradigm plan")

    return {
        "problem_family": profile.name,
        "key_bottlenecks": ["Scale to large hidden instances within strict time_limit_s and 4 GB RAM."],
        "stress_scaling_hint": "Scale primary entity counts 3x-6x from the public instance while keeping constraints feasible.",
        "strategies": [
            {
                "name": "exact_structured_solver",
                "paradigm": "Tight mathematical formulation (HiGHS MIP or CP-SAT) with preprocessing and anytime fallback",
                "solver_stack": "highspy only (or ortools.sat.python.cp_model only — never both)",
                "design": (
                    "Build a fast greedy feasible baseline first, then solve a tight pruned formulation with HiGHS or "
                    "CP-SAT using 2 threads and a strict deadline margin."
                ),
            },
            {
                "name": "anytime_metaheuristic",
                "paradigm": "Fast domain constructive heuristic + ALNS / ILS / VND local search",
                "solver_stack": "pure python + numpy",
                "design": (
                    "Construct a high-quality feasible solution rapidly and run multi-neighborhood local search / "
                    "destroy-and-repair until the safe deadline, recomputing objective_value exactly."
                ),
            },
        ],
    }


def _should_run_stress(cfg: _WorkflowConfig, profile: ProblemProfile, tools: Tools) -> bool:
    if cfg.stress_mode == "off":
        return False
    if getattr(tools, "_runner", None) is None:
        return False
    if cfg.stress_mode == "always":
        return True
    # "auto": trigger synthetic scaling stress tests whenever public coverage is tiny-only.
    return not profile.has_large_public


def _stage_generate_stress(
    *,
    profile: ProblemProfile,
    problem: Problem,
    tools: Tools,
    client: LLMClient,
    stress_hint: str,
    cfg: _WorkflowConfig,
) -> list[Instance]:
    messages = [
        LLMMessage(role="system", content=prompts.SYSTEM_OR_EXPERT),
        LLMMessage(role="user", content=prompts.stress_generator_prompt(profile, stress_hint)),
    ]
    for attempt in range(1, 3):
        try:
            resp = _call_llm_safe(client, messages, tools=tools, tag=f"stress_gen_{attempt}")
            tools.log_file(f"reply_stress_gen_{attempt}.md", resp.content)
        except Exception as exc:
            tools.log(f"stress generator LLM call failed: {exc}")
            return []

        gen_code = prompts.extract_code(resp.content, required_symbol="def generate_stress_instances")
        if not gen_code:
            messages = [
                messages[0],
                messages[1],
                LLMMessage(role="assistant", content=resp.content),
                LLMMessage(role="user", content=prompts.NO_CODE_PROMPT),
            ]
            continue

        tools.log_file(f"stress_gen_{attempt}.py", gen_code)
        instances, err = execute_stress_generator(
            generator_code=gen_code,
            problem=problem,
            tools=tools,
            stress_time_limit_s=cfg.stress_time_limit_s,
            max_instances=cfg.stress_max_instances,
        )
        if not err and instances:
            return instances
        tools.log(f"stress generator attempt #{attempt} error: {err}")
        messages = [
            messages[0],
            messages[1],
            LLMMessage(role="assistant", content=resp.content),
            LLMMessage(role="user", content=prompts.stress_fix_prompt(gen_code, err or "unknown error")),
        ]
    return []


def _build_strategy_candidate(
    *,
    next_id_fn,
    strategy: dict[str, Any],
    stage: str,
    profile: ProblemProfile,
    problem: Problem,
    tools: Tools,
    client: LLMClient,
    plan_summary: str,
    stress_instances: list[Instance],
    max_fix_attempts: int,
    budget_left_fn,
    register_fn,
    eval_lock: threading.Lock,
) -> CandidateRecord:
    initial_prompt = prompts.implement_prompt(profile, tools.environment, strategy, plan_summary)
    return _run_generate_and_repair(
        next_id_fn=next_id_fn,
        strategy_name=strategy["name"],
        stage=stage,
        parent_id=None,
        initial_prompt=initial_prompt,
        problem=problem,
        tools=tools,
        client=client,
        stress_instances=stress_instances,
        max_fix_attempts=max_fix_attempts,
        budget_left_fn=budget_left_fn,
        register_fn=register_fn,
        eval_lock=eval_lock,
    )


def _stage_escalate(
    *,
    next_id_fn,
    profile: ProblemProfile,
    problem: Problem,
    tools: Tools,
    client: LLMClient,
    ranked: list[CandidateRecord],
    stress_instances: list[Instance],
    max_fix_attempts: int,
    budget_left_fn,
    register_fn,
    eval_lock: threading.Lock,
) -> CandidateRecord:
    leaderboard_md = format_leaderboard(ranked, profile.objective)
    prompt_text = prompts.escalate_prompt(
        profile=profile,
        env=tools.environment,
        leaderboard_md=leaderboard_md,
        recent_candidates=ranked,
    )
    return _run_generate_and_repair(
        next_id_fn=next_id_fn,
        strategy_name="escalate_rescue",
        stage="escalate",
        parent_id=ranked[0].candidate_id if ranked else None,
        initial_prompt=prompt_text,
        problem=problem,
        tools=tools,
        client=client,
        stress_instances=stress_instances,
        max_fix_attempts=max_fix_attempts,
        budget_left_fn=budget_left_fn,
        register_fn=register_fn,
        eval_lock=eval_lock,
    )


def _run_generate_and_repair(
    *,
    next_id_fn,
    strategy_name: str,
    stage: str,
    parent_id: str | None,
    initial_prompt: str,
    problem: Problem,
    tools: Tools,
    client: LLMClient,
    stress_instances: list[Instance],
    max_fix_attempts: int,
    budget_left_fn,
    register_fn,
    eval_lock: threading.Lock,
) -> CandidateRecord:
    system_msg = LLMMessage(role="system", content=prompts.SYSTEM_OR_EXPERT)
    task_msg = LLMMessage(role="user", content=initial_prompt)
    messages = [system_msg, task_msg]

    best_local: CandidateRecord | None = None
    total_tries = 1 + max_fix_attempts

    for attempt in range(1, total_tries + 1):
        if attempt > 1 and budget_left_fn() <= 15:
            tools.log(f"{strategy_name}: stopping repair early due to time budget")
            break

        tag = f"{stage}_try{attempt}"
        try:
            resp = _call_llm_safe(client, messages, tools=tools, tag=tag)
        except Exception as exc:
            tools.log(f"{tag}: LLM call failed: {exc}")
            break

        tools.log_file(f"reply_{tag}.md", resp.content)
        code = prompts.extract_code(resp.content, required_symbol="def solve")
        if code is None:
            tools.log(f"{tag}: no Python code block extracted")
            messages = [
                system_msg,
                task_msg,
                LLMMessage(role="assistant", content=resp.content),
                LLMMessage(role="user", content=prompts.NO_CODE_PROMPT),
            ]
            continue

        cand_id = next_id_fn()
        tools.log_file(f"{cand_id}_{tag}.py", code)

        with eval_lock:
            record = evaluate_candidate(
                candidate_id=cand_id,
                strategy_name=strategy_name,
                stage=tag,
                code=code,
                tools=tools,
                problem=problem,
                stress_instances=stress_instances,
                parent_id=parent_id,
                provider=resp.provider,
                model=resp.model,
            )
        register_fn(record)
        if best_local is None or record.public_passed > best_local.public_passed:
            best_local = record

        if record.static_issues:
            tools.log(f"{cand_id} ({tag}): static preflight rejected ({record.static_issues[0][:120]})")
            feedback = prompts.fix_prompt(
                strategy_name=strategy_name,
                code=code,
                static_issues=record.static_issues,
                failures=[],
            )
            messages = [
                system_msg,
                task_msg,
                LLMMessage(role="assistant", content=resp.content),
                LLMMessage(role="user", content=feedback),
            ]
            continue

        tools.log(
            f"{cand_id} ({tag}): public {record.public_passed}/{record.public_total}"
            + (f", stress {record.stress_passed}/{record.stress_total}" if record.stress_total else "")
            + (f", pub_objs={record.public_objectives}" if record.public_objectives else "")
            + (f", stress_objs={record.stress_objectives}" if record.stress_objectives else "")
        )

        # Stop repairing once all public instances pass (stress failures are handled in evolution/escalation).
        if record.all_public_passed:
            best_local = record
            break

        feedback = prompts.fix_prompt(
            strategy_name=strategy_name,
            code=code,
            static_issues=[],
            failures=record.all_failures(),
        )
        messages = [
            system_msg,
            task_msg,
            LLMMessage(role="assistant", content=resp.content),
            LLMMessage(role="user", content=feedback),
        ]

    if best_local is None:
        best_local = CandidateRecord(
            candidate_id=f"{stage}_none",
            strategy_name=strategy_name,
            stage=stage,
            code="",
        )
    return best_local


def _call_llm_safe(
    client: LLMClient,
    messages: list[LLMMessage],
    *,
    tools: Tools,
    tag: str,
) -> LLMResponse:
    """Invoke LLM client with automatic reasoning-effort step-down on token-budget truncation."""
    try:
        resp = client.chat(messages)
    except LLMTruncatedError as exc:
        tools.log(
            f"{tag}: output truncated (reason={exc.reason}, reasoning_tokens={exc.reasoning_tokens}); "
            "retrying once with reasoning_effort='high'"
        )
        try:
            resp = client.chat(messages, reasoning_effort="high")
        except LLMTruncatedError:
            tools.log(f"{tag}: still truncated at 'high'; retrying once with reasoning_effort='low'")
            resp = client.chat(messages, reasoning_effort="low")

    tools.log(
        f"{tag}: llm={resp.provider}/{resp.model} ({resp.wire_api}, {resp.latency_s}s, "
        f"in={resp.usage.input_tokens}, out={resp.usage.output_tokens}, reason={resp.usage.reasoning_tokens})"
    )
    return resp


def _format_plan_summary(plan: dict[str, Any]) -> str:
    family = plan.get("problem_family", "")
    bottlenecks = plan.get("key_bottlenecks") or []
    lines = [f"- **Problem Family**: {family}"]
    if isinstance(bottlenecks, list) and bottlenecks:
        lines.append("- **Key Bottlenecks**:")
        for b in bottlenecks:
            lines.append(f"  - {b}")
    return "\n".join(lines)


def _strip_data_loader(code: str) -> str:
    """Remove a trailing `if __name__ == '__main__':` block from an existing solve.py file."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    lines = code.splitlines()
    for node in tree.body:
        if _is_main_guard(node):
            return "\n".join(lines[: node.lineno - 1]).rstrip() + "\n"
    return code

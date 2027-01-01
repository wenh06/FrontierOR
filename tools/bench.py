"""Unified Stage 1 sandbox-equivalent evaluation, paired benchmarking, and Docker runner.

Subcommands:
    run    Evaluate one solver directory across public or custom instances with core pinning and official checker.
    pair   Run A/B solvers interleaved inside each physical-core lane (alternating A->B / B->A order).
    docker Run arbitrary instance specs or public instances through the official 2 vCPU / 4 GB Docker sandbox.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import resource
import shutil
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def find_algo_python(root: Path = ROOT) -> Path:
    """Auto-discover the local algorithm venv Python binary without hardcoding the env hash."""
    candidates = sorted(root.glob(".envs/python-*/venv/bin/python"))
    if not candidates:
        raise FileNotFoundError(
            "No local algorithm environment found under .envs/python-*/venv/bin/python. " "Run `uv run frontieror init` first."
        )
    return candidates[-1]


def _expand_cpulist(spec: str) -> list[int]:
    """Parse a Linux cpulist string like '0,6' or '0-1,4' into sorted integer CPU IDs."""
    cpus: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def parse_sibling_lists(raw_lists: list[str]) -> list[str]:
    """Deduplicate and sort sysfs thread_siblings_list strings into canonical 'c0,c1' pairs."""
    seen: set[tuple[int, ...]] = set()
    for raw in raw_lists:
        ids = _expand_cpulist(raw)
        if ids:
            seen.add(tuple(ids))
    return [",".join(str(c) for c in pair) for pair in sorted(seen)]


def discover_core_lanes(root: Path | None = None) -> list[str]:
    """Discover physical-core hyperthread sibling pairs from Linux sysfs."""
    cpu_root = Path("/sys/devices/system/cpu") if root is None else root
    raw_lists: list[str] = []
    for sib_file in sorted(cpu_root.glob("cpu[0-9]*/topology/thread_siblings_list")):
        try:
            raw_lists.append(sib_file.read_text().strip())
        except OSError:
            continue
    return parse_sibling_lists(raw_lists)


def default_lanes(core_lanes: list[str]) -> int:
    """Leave one physical core free for OS/IO when multiple cores are available."""
    if not core_lanes:
        return max(1, (os.cpu_count() or 2) // 2)
    return max(1, len(core_lanes) - 1)


def resolve_instances(slug: str, raw_paths: list[str] | None, root: Path = ROOT) -> list[Path]:
    """Resolve instance files from explicit files/directories or fall back to public instances."""
    if not raw_paths:
        prob_dir = root / "data" / "problems" / slug
        if not prob_dir.is_dir():
            raise FileNotFoundError(f"Problem directory not found: {prob_dir}")
        files = sorted(
            p
            for p in prob_dir.rglob("*.json")
            if "checker" not in p.parts
            and p.name != "index.json"
            and "solution" not in p.name.lower()
            and "result" not in p.name.lower()
        )
        # Prefer explicit public/instances subdirs if present
        inst_files = [p for p in files if "instance" in str(p.relative_to(prob_dir)).lower()]
        return inst_files or files

    resolved: list[Path] = []
    for raw in raw_paths:
        path = Path(raw)
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if path.is_dir():
            resolved.extend(sorted(path.glob("*.json")))
        elif path.is_file():
            resolved.append(path)
        else:
            raise FileNotFoundError(f"Instance path not found: {raw}")
    return resolved


def resolve_checker(slug: str, checker_arg: str | None, root: Path = ROOT) -> Path:
    if checker_arg:
        path = Path(checker_arg).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checker not found: {path}")
        return path
    default_path = root / "data" / "problems" / slug / "checker" / "feasibility_check.py"
    if not default_path.is_file():
        raise FileNotFoundError(f"Default checker not found: {default_path}")
    return default_path


@dataclass
class RunResult:
    solver: str
    instance: str
    status: str  # ok | infeasible | timeout | crash | missing_output | checker_error
    feasible: bool
    objective: float | None
    wall_s: float
    time_share: float
    rss_mb: float | None
    exit_code: int | None
    note: str = ""


def _wait_with_rusage(proc: subprocess.Popen[bytes], timeout_s: float) -> tuple[int | None, float | None]:
    """Wait for a child process with timeout, returning (exit_code_or_None, peak_rss_mb)."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            pid, raw_status, rusage = os.wait4(proc.pid, os.WNOHANG)
        except ChildProcessError:
            return proc.poll(), None
        if pid == proc.pid:
            code = os.waitstatus_to_exitcode(raw_status)
            proc.returncode = code
            rss_mb = round(rusage.ru_maxrss / 1024.0, 1) if getattr(rusage, "ru_maxrss", 0) else None
            return code, rss_mb
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            try:
                _, _, rusage = os.wait4(proc.pid, 0)
                rss_mb = round(rusage.ru_maxrss / 1024.0, 1) if getattr(rusage, "ru_maxrss", 0) else None
            except ChildProcessError:
                rss_mb = None
            proc.returncode = -signal.SIGKILL
            return None, rss_mb
        time.sleep(min(0.05, remaining))


def _last_nonempty_line(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        lines = [line.strip() for line in path.read_text(errors="replace").splitlines() if line.strip()]
        return lines[-1][:120] if lines else ""
    except OSError:
        return ""


def run_one_native(
    *,
    slug: str,
    solver_dir: Path,
    solver_name: str,
    inst_path: Path,
    checker_path: Path,
    out_root: Path,
    time_limit_s: int,
    algo_python: Path,
    core_pin: str | None = None,
) -> RunResult:
    """Execute one solver on one instance in a sandbox-mimicking environment and verify via checker."""
    work = out_root / solver_name / inst_path.stem
    if work.exists():
        shutil.rmtree(work)
    (work / "out").mkdir(parents=True)
    (work / "tmp").mkdir(parents=True)
    sol_path = work / "out" / "solution.json"
    res_path = work / "result.json"
    log_path = work / "log.txt"

    env = {
        "PATH": f"{algo_python.parent}:{os.environ.get('PATH', '')}",
        "HOME": str(work / "tmp"),
        "TMPDIR": str(work / "tmp"),
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2",
        "SANDBOX_PROBLEM": slug,
    }
    cmd = [
        str(algo_python),
        "solve.py",
        "--problem",
        slug,
        "--instance",
        str(inst_path.resolve()),
        "--output",
        str(sol_path.resolve()),
        "--time-limit",
        str(time_limit_s),
    ]
    if core_pin and shutil.which("taskset"):
        cmd = ["taskset", "-c", core_pin, *cmd]

    start = time.monotonic()
    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=solver_dir.resolve(),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        code, rss_mb = _wait_with_rusage(proc, float(time_limit_s))
    wall_s = round(time.monotonic() - start, 2)

    if code is None:
        result = RunResult(
            solver=solver_name,
            instance=inst_path.stem,
            status="timeout",
            feasible=False,
            objective=None,
            wall_s=wall_s,
            time_share=1.0,
            rss_mb=rss_mb,
            exit_code=None,
            note=f"killed after {time_limit_s}s",
        )
    elif code != 0:
        result = RunResult(
            solver=solver_name,
            instance=inst_path.stem,
            status="crash",
            feasible=False,
            objective=None,
            wall_s=wall_s,
            time_share=1.0,
            rss_mb=rss_mb,
            exit_code=code,
            note=_last_nonempty_line(log_path),
        )
    elif not sol_path.is_file():
        result = RunResult(
            solver=solver_name,
            instance=inst_path.stem,
            status="missing_output",
            feasible=False,
            objective=None,
            wall_s=wall_s,
            time_share=1.0,
            rss_mb=rss_mb,
            exit_code=code,
            note="solution.json not written",
        )
    else:
        chk = subprocess.run(
            [
                str(algo_python),
                str(checker_path.resolve()),
                "--instance_path",
                str(inst_path.resolve()),
                "--solution_path",
                str(sol_path.resolve()),
                "--result_path",
                str(res_path.resolve()),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if chk.returncode != 0 or not res_path.is_file():
            err = (chk.stderr or chk.stdout or "").strip().splitlines()
            result = RunResult(
                solver=solver_name,
                instance=inst_path.stem,
                status="checker_error",
                feasible=False,
                objective=None,
                wall_s=wall_s,
                time_share=1.0,
                rss_mb=rss_mb,
                exit_code=code,
                note=err[-1][:120] if err else "checker failed",
            )
        else:
            data = json.loads(res_path.read_text())
            feasible = bool(data.get("feasible"))
            obj_raw = data.get("computed_objective_value")
            objective = float(obj_raw) if feasible and obj_raw is not None else None
            violations = data.get("violations") or []
            note = str(violations[0])[:120] if (not feasible and violations) else ""
            time_share = round(min(1.0, wall_s / time_limit_s), 4) if feasible else 1.0
            result = RunResult(
                solver=solver_name,
                instance=inst_path.stem,
                status="ok" if feasible else "infeasible",
                feasible=feasible,
                objective=objective,
                wall_s=wall_s,
                time_share=time_share,
                rss_mb=rss_mb,
                exit_code=code,
                note=note,
            )

    (work / "summary.json").write_text(json.dumps(asdict(result), indent=2))
    return result


def _fmt_obj(val: float | None) -> str:
    if val is None:
        return "-"
    if abs(val - round(val)) < 1e-6:
        return f"{round(val):,}"
    return f"{val:,.3f}"


def _print_run_table(results: list[RunResult]) -> None:
    hdr = (
        f"{'instance':24s} {'status':10s} {'feasible':8s} {'objective':>14s} " f"{'wall_s':>8s} {'ts':>7s} {'rss_mb':>7s}  note"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(results, key=lambda x: x.instance):
        rss_s = f"{r.rss_mb:.1f}" if r.rss_mb is not None else "-"
        print(
            f"{r.instance[:24]:24s} {r.status[:10]:10s} {r.feasible!s:8s} {_fmt_obj(r.objective):>14s} "
            f"{r.wall_s:>7.2f}s {r.time_share:>7.4f} {rss_s:>7s}  {r.note}"
        )
    passed = sum(1 for r in results if r.feasible)
    mean_ts = sum(r.time_share for r in results) / len(results) if results else 1.0
    print(f"\nPassed: {passed}/{len(results)} | Mean time_share: {mean_ts:.4f}")


def _delta_pct(obj_a: float, obj_b: float, sense: str) -> float:
    """Return signed relative change of B vs A; positive means B is better."""
    denom = abs(obj_a) if abs(obj_a) > 1e-12 else 1.0
    if sense == "min":
        return (obj_a - obj_b) / denom * 100.0
    return (obj_b - obj_a) / denom * 100.0


def _winner(ra: RunResult, rb: RunResult, sense: str) -> str:
    if ra.feasible and not rb.feasible:
        return ra.solver
    if rb.feasible and not ra.feasible:
        return rb.solver
    if not ra.feasible and not rb.feasible:
        return "both_fail"
    assert ra.objective is not None and rb.objective is not None
    diff = ra.objective - rb.objective if sense == "min" else rb.objective - ra.objective
    tol = 1e-9 * max(1.0, abs(ra.objective), abs(rb.objective))
    if diff > tol:
        return rb.solver
    if diff < -tol:
        return ra.solver
    return "tie"


def _default_out_dir(prefix: str, slug: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return ROOT / "runs" / "_bench" / f"{prefix}_{slug}_{stamp}"


def cmd_run(args: argparse.Namespace) -> int:
    algo_py = find_algo_python()
    solver_dir = Path(args.solver).resolve() if args.solver else (ROOT / "algorithms" / args.slug)
    if not (solver_dir / "solve.py").is_file():
        raise FileNotFoundError(f"solve.py not found under {solver_dir}")
    checker = resolve_checker(args.slug, args.checker)
    instances = resolve_instances(args.slug, args.instances)
    if not instances:
        raise FileNotFoundError(f"No instances found for {args.slug}")
    out_dir = Path(args.out).resolve() if args.out else _default_out_dir("run", args.slug)
    out_dir.mkdir(parents=True, exist_ok=True)

    core_lanes = discover_core_lanes() if args.pin_cores else []
    n_lanes = max(1, args.lanes) if args.lanes else default_lanes(core_lanes)
    n_lanes = min(n_lanes, len(instances))

    def _worker(lane_idx: int) -> list[RunResult]:
        pin = core_lanes[lane_idx] if (args.pin_cores and lane_idx < len(core_lanes)) else None
        out: list[RunResult] = []
        for inst in instances[lane_idx::n_lanes]:
            out.append(
                run_one_native(
                    slug=args.slug,
                    solver_dir=solver_dir,
                    solver_name=solver_dir.name,
                    inst_path=inst,
                    checker_path=checker,
                    out_root=out_dir,
                    time_limit_s=args.time_limit,
                    algo_python=algo_py,
                    core_pin=pin,
                )
            )
        return out

    with ThreadPoolExecutor(max_workers=n_lanes) as ex:
        nested = list(ex.map(_worker, range(n_lanes)))
    results = [r for batch in nested for r in batch]
    _print_run_table(results)
    (out_dir / "summary.json").write_text(json.dumps([asdict(r) for r in results], indent=2))
    print(f"Saved: {out_dir / 'summary.json'}")
    return 0 if all(r.feasible for r in results) else 1


def cmd_pair(args: argparse.Namespace) -> int:
    algo_py = find_algo_python()
    solver_a = Path(args.solver_a).resolve()
    solver_b = Path(args.solver_b).resolve()
    for d in (solver_a, solver_b):
        if not (d / "solve.py").is_file():
            raise FileNotFoundError(f"solve.py not found under {d}")
    checker = resolve_checker(args.slug, args.checker)
    instances = resolve_instances(args.slug, args.instances)
    if not instances:
        raise FileNotFoundError(f"No instances found for {args.slug}")
    out_dir = Path(args.out).resolve() if args.out else _default_out_dir("pair", args.slug)
    out_dir.mkdir(parents=True, exist_ok=True)

    core_lanes = discover_core_lanes() if args.pin_cores else []
    n_lanes = max(1, args.lanes) if args.lanes else default_lanes(core_lanes)
    n_lanes = min(n_lanes, len(instances))

    def _lane_worker(lane_idx: int) -> list[tuple[str, RunResult, RunResult]]:
        pin = core_lanes[lane_idx] if (args.pin_cores and lane_idx < len(core_lanes)) else None
        out: list[tuple[str, RunResult, RunResult]] = []
        for pos in range(lane_idx, len(instances), n_lanes):
            inst = instances[pos]
            if pos % 2 == 0:
                ra = run_one_native(
                    slug=args.slug,
                    solver_dir=solver_a,
                    solver_name=args.name_a,
                    inst_path=inst,
                    checker_path=checker,
                    out_root=out_dir,
                    time_limit_s=args.time_limit,
                    algo_python=algo_py,
                    core_pin=pin,
                )
                rb = run_one_native(
                    slug=args.slug,
                    solver_dir=solver_b,
                    solver_name=args.name_b,
                    inst_path=inst,
                    checker_path=checker,
                    out_root=out_dir,
                    time_limit_s=args.time_limit,
                    algo_python=algo_py,
                    core_pin=pin,
                )
            else:
                rb = run_one_native(
                    slug=args.slug,
                    solver_dir=solver_b,
                    solver_name=args.name_b,
                    inst_path=inst,
                    checker_path=checker,
                    out_root=out_dir,
                    time_limit_s=args.time_limit,
                    algo_python=algo_py,
                    core_pin=pin,
                )
                ra = run_one_native(
                    slug=args.slug,
                    solver_dir=solver_a,
                    solver_name=args.name_a,
                    inst_path=inst,
                    checker_path=checker,
                    out_root=out_dir,
                    time_limit_s=args.time_limit,
                    algo_python=algo_py,
                    core_pin=pin,
                )
            out.append((inst.stem, ra, rb))
        return out

    with ThreadPoolExecutor(max_workers=n_lanes) as ex:
        nested = list(ex.map(_lane_worker, range(n_lanes)))
    pairs = sorted([p for batch in nested for p in batch], key=lambda x: x[0])

    hdr = (
        f"{'instance':24s} {args.name_a + ' obj (wall)':>22s} " f"{args.name_b + ' obj (wall)':>22s} {'B_better%':>10s}  winner"
    )
    print(hdr)
    print("-" * len(hdr))
    wins_a = wins_b = ties = 0
    deltas: list[float] = []
    report_rows: list[dict[str, Any]] = []
    for name, ra, rb in pairs:
        w = _winner(ra, rb, args.sense)
        if w == args.name_a:
            wins_a += 1
        elif w == args.name_b:
            wins_b += 1
        elif w == "tie":
            ties += 1
        delta_s = "-"
        delta_val: float | None = None
        if ra.feasible and rb.feasible and ra.objective is not None and rb.objective is not None:
            delta_val = _delta_pct(ra.objective, rb.objective, args.sense)
            deltas.append(delta_val)
            delta_s = f"{delta_val:+.2f}%"
        a_col = f"{_fmt_obj(ra.objective)} ({ra.wall_s:.1f}s)" if ra.feasible else f"{ra.status} ({ra.wall_s:.1f}s)"
        b_col = f"{_fmt_obj(rb.objective)} ({rb.wall_s:.1f}s)" if rb.feasible else f"{rb.status} ({rb.wall_s:.1f}s)"
        print(f"{name[:24]:24s} {a_col:>22s} {b_col:>22s} {delta_s:>10s}  {w}")
        report_rows.append(
            {
                "instance": name,
                "a": asdict(ra),
                "b": asdict(rb),
                "b_better_pct": delta_val,
                "winner": w,
            }
        )

    mean_delta = sum(deltas) / len(deltas) if deltas else 0.0
    mean_ts_a = sum(ra.time_share for _, ra, _ in pairs) / len(pairs) if pairs else 1.0
    mean_ts_b = sum(rb.time_share for _, _, rb in pairs) / len(pairs) if pairs else 1.0
    print(
        f"\n{args.name_a} wins: {wins_a} | {args.name_b} wins: {wins_b} | ties: {ties} | "
        f"mean {args.name_b} gain: {mean_delta:+.2f}% | "
        f"mean ts: {args.name_a}={mean_ts_a:.4f}, {args.name_b}={mean_ts_b:.4f}"
    )
    payload = {
        "slug": args.slug,
        "sense": args.sense,
        "name_a": args.name_a,
        "name_b": args.name_b,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "mean_b_better_pct": mean_delta,
        "mean_ts_a": mean_ts_a,
        "mean_ts_b": mean_ts_b,
        "rows": report_rows,
    }
    (out_dir / "pair.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved: {out_dir / 'pair.json'}")
    return 0


def cmd_docker(args: argparse.Namespace) -> int:
    from frontieror.cli import _runner
    from frontieror.config import load_project
    from frontieror.data import Instance, load_problems

    project = load_project()
    problems = {p.slug: p for p in load_problems(project)}
    runner = _runner(project, docker=True)

    jobs: list[tuple[str, Instance]] = []
    for slug in args.public or []:
        if slug not in problems:
            raise KeyError(f"Unknown problem slug: {slug}")
        for inst in problems[slug].instances:
            jobs.append((slug, inst))
    for spec in args.specs:
        slug, rest = spec.split("=", 1)
        path_s, limit_s = rest.rsplit(":", 1)
        if slug not in problems:
            raise KeyError(f"Unknown problem slug: {slug}")
        p = Path(path_s).resolve()
        jobs.append((slug, Instance(name=p.stem, path=p, time_limit_s=int(limit_s))))

    if not jobs:
        print("No Docker jobs specified. Pass --public <slug...> or <slug>=<instance.json>:<time_limit>.")
        return 1

    ok = True
    for slug, inst in jobs:
        keep = project.runs_dir / "_bench_docker" / slug / inst.name
        res = runner.run(project.algorithms_dir / slug, problems[slug], inst, keep)
        ts = min(1.0, res.wall_s / inst.time_limit_s) if res.status == "ok" else 1.0
        if res.status != "ok":
            ok = False
        print(
            f"{slug:16s} {inst.name[:28]:28s} {res.status:10s} obj={_fmt_obj(res.objective):>14s} "
            f"wall={res.wall_s:>6.2f}s/{inst.time_limit_s}s ts={ts:.4f} {res.message[:80]}",
            flush=True,
        )
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 1 benchmarking & Docker verification CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run one solver on public or custom instances.")
    p_run.add_argument("--slug", required=True)
    p_run.add_argument("--solver", default=None, help="Path to solver directory (default: algorithms/<slug>).")
    p_run.add_argument("--instances", nargs="*", default=None, help="Instance files or directories.")
    p_run.add_argument("--time-limit", type=int, default=60)
    p_run.add_argument("--lanes", type=int, default=0, help="Concurrent core lanes (0 = auto).")
    p_run.add_argument("--pin-cores", action=argparse.BooleanOptionalAction, default=True)
    p_run.add_argument("--checker", default=None)
    p_run.add_argument("--out", default=None)
    p_run.set_defaults(func=cmd_run)

    p_pair = sub.add_parser("pair", help="Paired A/B benchmark interleaved inside physical-core lanes.")
    p_pair.add_argument("--slug", required=True)
    p_pair.add_argument("--solver-a", required=True)
    p_pair.add_argument("--solver-b", required=True)
    p_pair.add_argument("--name-a", default="A")
    p_pair.add_argument("--name-b", default="B")
    p_pair.add_argument("--instances", nargs="*", default=None)
    p_pair.add_argument("--time-limit", type=int, default=60)
    p_pair.add_argument("--lanes", type=int, default=0)
    p_pair.add_argument("--pin-cores", action=argparse.BooleanOptionalAction, default=True)
    p_pair.add_argument("--sense", choices=["min", "max"], default="min")
    p_pair.add_argument("--checker", default=None)
    p_pair.add_argument("--out", default=None)
    p_pair.set_defaults(func=cmd_pair)

    p_doc = sub.add_parser("docker", help="Run inside official 2 vCPU / 4 GB Docker sandbox.")
    p_doc.add_argument("--public", nargs="*", default=None, help="Run all public instances for these slugs.")
    p_doc.add_argument("specs", nargs="*", help="Custom specs formatted as <slug>=<instance.json>:<time_limit>.")
    p_doc.set_defaults(func=cmd_docker)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Ensure resource module is imported cleanly on Linux for rusage typing
    _ = resource.RUSAGE_CHILDREN
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

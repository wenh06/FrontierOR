# FrontierOR Stage 1 Operational Playbook

Team **Revenger** (`main` track). Concise engineering & solver reference prepared on `2027-01-01` ahead of **Stage 1 Round 1 (`2027-01-04 13:00 UTC+8`)**.

---

## 1. Disjoint FrontierOR-180 Taxonomy (Zero Testing Leakage)

Aggregate counts from `/Data1/wenh06/frontieror_benchmarks/frontieror-180/metadata/paper_meta_info.json` and `metadata/hardset/hardset.json`, **strictly excluding all Testing 8 slugs** (`barnhart2000`, `bodur2017`, `cordeau2006`, `fischetti1998`, `hoffman1993`, `nagy2015`, `stocksim2026`, `wang2019_lmts`).

- **Disjoint pool:** `174 / 180` tasks (`6` Testing overlap excluded); `direction`: `min=141`, `max=33`.
- **Disjoint hardset:** `49 / 50` tasks (`1` Testing overlap excluded).

### By Primary Problem Class

| Problem Class | Disjoint Total (174) | Disjoint Hardset (49) | Seen in Testing? |
| --- | :---: | :---: | :---: |
| Scheduling | **49** | **12** | Only Set Partitioning (`hoffman1993`) — **no Job Shop / RCPSP / Flow Shop** |
| Routing | **34** | **16** | Yes (`cordeau2006`, `nagy2015`, `fischetti1998`, `wang2019_lmts`) |
| Knapsack & Selection | **17** | 1 | **No** |
| Graph Optimization | **16** | 4 | **No** (pure graph/cut/coloring/clique) |
| Facility Location | **12** | 3 | Stochastic CFLP (`bodur2017`) |
| Inventory & Lot Sizing | **10** | 3 | Perishables (`stocksim2026`) |
| Network Design | **9** | 3 | Yes (`barnhart2000`) |
| Packing, Cutting & Loading | **8** | 3 | **No** |
| Assignment & Matching | **6** | 1 | **No** |
| Network Flow | **5** | 0 | Only ODIMCF (`barnhart2000`) |
| Clustering & Districting | 2 | 2 | **No** |
| Resource Allocation & Blending | 2 | 1 | **No** |
| General Mathematical Programming | 2 | 0 | **No** |
| Dynamic Decision & Control | 1 | 0 | **No** |
| Unclassified (`None`) | 1 | 0 | — |

### By Formulation Family, Uncertainty & Hierarchy

| Dimension | Disjoint Total (174) | Disjoint Hardset (49) | Stage 1 Blind-Spot Note |
| --- | :---: | :---: | --- |
| Mixed-integer / mixed-discrete linear | 62 | 20 | Primary HiGHS / SCIP territory |
| Binary linear | 42 | 12 | HiGHS / CP-SAT / CG |
| **Quadratic** (`BQP=11`, `MIQCQP=7`, `MIQP=5`, indicator/QCQP=2) | **25** (14%) | **7** (14%) | **Not seen in Testing; HiGHS rejects MIQP!** |
| **Nonlinear** (`MINLP=6`, `BNLP=4`, `INLP=3`, `NLP=1`, indicator=1) | **15** (9%) | **3** (6%) | **Not seen in Testing; needs linearization / `pyscipopt` / metaheuristics** |
| Integer linear | 12 | 4 | CP-SAT / HiGHS |
| Combinatorial (non-algebraic) | 9 | 3 | `numba` heuristics / `pyvrp` / custom B&B |
| Disjunctive | 4 | 0 | Big-M (tight!) or CP-SAT `only_enforce_if` |
| Continuous linear | 3 | 0 | HiGHS IPM / `PDLP` |
| Conic / SDP (`MISOCP`) | 1 | 0 | `cvxpy` + `clarabel` / `pyscipopt` |
| Cumulative scheduling / CP | 1 | 0 | OR-Tools `CP-SAT` |
| **Uncertainty:** `stochastic` / `robust` / `distributionally_robust` | 17 / 2 / 2 | 4 / 0 / 1 | C&CG / Benders / tight volume big-M |
| **Hierarchy:** `bilevel` | **4** | 0 | KKT / strong duality / adversarial B&B |

---

## 2. Problem-Type → Solver Engine Decision Matrix

Pick the **strongest native paradigm first**; use multi-solver time-splitting only as a safety fallback.

| Problem Type | Primary Engine / Method | Secondary / Fallback |
| --- | --- | --- |
| **Routing / VRP / DARP / PDPTW / OP** | `pyvrp==0.14.1` (C++ HGS) or **sparse-graph HiGHS iterative cut-set B&C** (proved `0.858 → 1.000` on `fischetti1998`) | `numba` ALNS + Set Partitioning route pool MIP |
| **Scheduling (Job Shop / Flow Shop / RCPSP)** | OR-Tools **`CP-SAT`** (`add_no_overlap`, `add_cumulative`, `add_circuit`) with 2 workers + hint warm-start | `pyjobshop==0.0.9` / `numba` dispatching + simulated annealing |
| **Set Partitioning / Crew Scheduling** | Checker-exact 0-based clipping + singleton/duplicate reduction + **SCIP → CP-SAT → HiGHS** isolated subprocess race | Root LP + reduced-cost column pool MIP + LNS |
| **Packing & Cutting (1D/2D/3D Bin, Strip, Cutting Stock)** | `CP-SAT` (`add_no_overlap_2d`) for small/medium geometric instances; **Column Generation** (HiGHS RMP + DP/MIP pricing) for 1D cutting stock | `numba` skyline/guillotine constructive + LNS |
| **Continuous Convex QP** | `highspy` via `passHessian` (verified `kOptimal`) | `cvxpy==1.10.0` + `osqp==1.1.3` / `clarabel==0.11.1` |
| **MIQP / BQP / QAP / Bilinear** | Glover/McCormick linearization → HiGHS / CP-SAT (`add_multiplication_equality` for integer bilinear), or **`pyscipopt==6.4.0`** for general MIQP/MIQCQP | `numba` Tabu Search / SA / 2-opt swap / VNS |
| **MINLP / Non-convex NLP** | Piecewise-linearization / McCormick envelopes → HiGHS/CP-SAT, or `pyscipopt==6.4.0` | Multi-start `scipy.optimize` + discrete local search |
| **Graph Optimization (Max-Cut / Coloring / Clique / MIS)** | Binary linear MIP (HiGHS) or CP-SAT for small/medium; `rustworkx==0.18.1` for fast graph primitives | `numba` Tabu / ILS / Breakout Local Search |
| **Stochastic (Two-Stage / Multi-Stage)** | Deterministic equivalent with **tight per-item / volume-based big-M** (never aggregate `sum_j max_j * v`!), L-shaped Benders (HiGHS) | Coarse-tree / scenario reduction + fast `numba` local search |
| **Robust / Distributionally Robust & Bilevel** | **C&CG** (alternating master MIP + adversarial subproblem MIP/dual); KKT or strong-duality single-level reformulation for linear inner problems | Adversarial counterexample pool + heuristic outer loop |
| **Huge LPs / Network Flow** | `networkx.min_cost_flow` / `maximum_flow` for pure flows; OR-Tools **`PDLP`** / HiGHS IPM for massive LPs | Reduced-cost active-set column subsetting |

---

## 3. Verified Empirical Engine & Sandbox Facts (`2027-01-01` Probes)

All probes run directly inside `.envs/python-3.14-2778e37a5f80/venv/bin/python` (no extra packages installed):

### HiGHS `1.15.1` (`highspy`) — Process Isolated from OR-Tools

- **Continuous convex QP (`passHessian`):** **WORKS** (`HighsStatus.kOk`, `HighsModelStatus.kOptimal`, verified `obj=-4.5` at `[0.5, 1.5]`).
- **MIQP (`passHessian` + integer vars):** **REJECTED** (`passHessian` returns `kOk`, but `run()` returns `HighsStatus.kError` / `kNotset`). Do not pass Hessians to integer models in HiGHS.
- **Lazy Constraints (`kCallbackMipDefineLazyConstraints` and `cbMipDefineLazyConstraints.subscribe`):** **DO NOT FIRE** in HiGHS `1.15.1` (both return `kOk`, `fired=0`, solved to subtour `obj=6.0`). Use **iterative outer cut loops** (solve → check violations → add rows → re-solve) instead of assuming live lazy cuts.
- **Thread lock trap (from Testing):** The first `run()` call in a process locks HiGHS's global executor thread count; calling `run()` with a different `threads` value later fails immediately with `kError`. Keep one thread count per process.
- **Uninterruptible root cut rounds (from Testing):** HiGHS only checks `time_limit` between root cut rounds; large models can overrun by 2–15 s. Wrap heavy solves in a **killable `fork()` child** (`tools/solver_skeleton.py:run_killable_fork`) that writes improving incumbents atomically via `kCallbackMipImprovingSolution`. Never invoke HiGHS in parent before `fork()`.

### OR-Tools `9.15.6755` — Process Isolated from `highspy`

- **ABI collision rule (`AGENTS.md` §3):** Never import both `highspy` and `ortools` in the same Python process (`libhighs` symbol clash). Pair them via `tools/solver_skeleton.py:run_isolated_subprocess`.
- **`cp_model` (CP-SAT):** **WORKS** — verified `add_no_overlap`, `add_no_overlap_2d`, `add_cumulative`, `add_circuit`, and `add_multiplication_equality` together (`OPTIMAL`, `0.016s`).
- **`pywraplp` `SCIP`:** Available (`SCIP 10.0.0 [LP solver: SoPlex 8.0.0]`), works for linear MIP; **rejects quadratic objectives (`TypeError`)**. Use `pyscipopt==6.4.0` for MIQP/MIQCQP/MINLP. Also note `pywraplp` has no streaming solution callback — use a watchdog thread calling `solver.InterruptSolve()` well before deadline (2.5 s margin).
- **`pywraplp` `PDLP`:** Available and verified for LP.

### SciPy `1.18.1` & NetworkX `3.7`

- Verified working: `scipy.optimize.milp`, `scipy.optimize.linear_sum_assignment`, `networkx.min_cost_flow`, `networkx.maximum_flow`.

### On-Demand Extra PyPI Packages (Verified on Python 3.14 Docker Sandbox)

Keep `requirements = []` in `frontieror.toml` until a round actually uses a package; add **only** what that round needs (each extra batch adds ~3 min Docker env build time).

- **High-value first batch candidates:** `pyscipopt==6.4.0` (MIQP/MINLP), `numba==0.68.1` (JIT local search; note `/tmp` is 64 MB tmpfs & read-only env so `cache=True` cannot persist across instances), `pyvrp==0.14.1` (C++ HGS routing), `rustworkx==0.18.1` (fast Rust graph ops).
- **Round-specific candidates:** `cvxpy==1.10.0`, `clarabel==0.11.1`, `osqp==1.1.3` (conic/QP), `pyjobshop==0.0.9` (scheduling), `python-sat==1.9.dev28` (exact SAT/MaxSAT; dev version must be pinned).
- **PyVRP 0.14 API cheat sheet:** `m.add_location(x, y)` → `Location`; `add_depot(loc)` / `add_client(loc, delivery=..., pickup=..., tw_early=..., tw_late=...)`; `add_edge(loc_a, loc_b, distance=..., duration=...)`; `add_vehicle_type(num, capacity=..., fixed_cost=...)`; `m.solve(stop=pyvrp.stop.MaxRuntime(t), display=False)` → `res.best` (`routes`, `is_feasible`, `distance_cost`).

### Sandbox Limits & Packaging

- Docker image: `public.ecr.aws/c1l9o3a2/sandbox-python-base:3.14` (algorithms) / `:3.12` (checkers).
- Limits: **2 vCPUs**, **4 GB RAM**, `--network none`, `--read-only`, `tmpfs /tmp` **64 MB**, max **4 MB** zip, max **16 MB** `solution.json`.
- Any timeout, OOM, crash, or infeasible output scores **0**.
- `frontieror submit` packs **only active round slugs** under `algorithms/<slug>/`; each folder must be **self-contained** (never `import tools`).

---

## 4. Stage 1 Weekly Execution SOP (Mon `13:00` → Sat `12:59` UTC+8)

Daily quota: **1 submission/day** Mon–Fri (max 5/round), resets `13:00 UTC+8`.

1. **Monday (Release + Triage + Baselines):**
   - `uv run --no-sync frontieror init` (download 10 new problems).
   - Classify all 10 problems by class, formulation family, instance size, and public-vs-hidden risk (flag `tiny-only` problems immediately).
   - Decide minimal `[environment] requirements` needed for the round.
   - Build clean, guaranteed-feasible baseline solvers for all 10 problems using primitives copied from `tools/solver_skeleton.py`.
   - Verify 10/10 pass via `uv run --no-sync frontieror test --docker`.
2. **Tuesday (Anchor Submission):**
   - Ask explicit user permission → submit first full 10/10 baseline (`uv run --no-sync frontieror submit --yes`).
   - Record full per-instance scores in `SUBMISSIONS.md` to reveal exact private-set score gaps.
3. **Wednesday – Thursday (Deep Engineering on Weakest 3–5 Problems):**
   - Prioritize problems with largest `(target - current_score) / 10` drag.
   - Prefer **algorithmic upgrades** (tighter formulation, `pyvrp`, `CP-SAT`, `SCIP`/`pyscipopt`, `numba` JIT, iterative B&C, C&CG) over brittle schedule tuning.
   - Validate every change with **paired interleaved benchmarks pinned to physical cores** (`tools/bench.py pair`) and **Docker checks** (`tools/bench.py docker`).
   - Submit daily improved checkpoint with explicit user permission.
4. **Friday (Consolidation & Final Round Submission):**
   - Run full `uv run --no-sync frontieror test --docker` regression across all 10 slugs.
   - Run `uv run --no-sync pytest -q` and `pre-commit run --all-files`.
   - With explicit user permission, submit final round build before `Sat 12:59 UTC+8`; log results in `SUBMISSIONS.md`.

### Local Tooling Quick Reference

```bash
# Single solver run (auto core-pinning, official checker, RSS & time_share)
uv run --no-sync python tools/bench.py run --slug <slug> --time-limit 60

# Paired A/B benchmark interleaved inside each physical-core lane (alternating A->B / B->A)
uv run --no-sync python tools/bench.py pair --slug <slug> \
  --solver-a algorithms/<slug> --solver-b tmp/cand_<slug> \
  --instances tmp/inst_<slug>/ --time-limit 60 --sense min

# Official 2 vCPU / 4 GB Docker sandbox check on public or custom instances
uv run --no-sync python tools/bench.py docker --public <slug1> <slug2>
uv run --no-sync python tools/bench.py docker <slug>=path/to/instance.json:60
```

# FrontierOR

[![format-check](https://github.com/wenh06/FrontierOR/actions/workflows/check-formatting.yml/badge.svg)](https://github.com/wenh06/FrontierOR/actions/workflows/check-formatting.yml)

Solution repository for **The FrontierOR Challenge: Agentic Algorithm Design for Operations Research**.

[Challenge Website](https://frontieror-challenge.com/) |
[White Paper](https://frontieror-challenge.com/white-paper.pdf) |
[FAQ](https://frontieror-challenge.com/faq) |
[Starter Repo](https://github.com/Alpha-Z-Pte-Ltd/frontieror-challenge-starter) |
[Benchmark Repo](https://github.com/Minw913/FrontierOR) |
[HF Dataset](https://huggingface.co/datasets/frontieror/FrontierOR)

<!-- toc -->

- [Overview](#overview)
- [Tracks & Sandbox Environment](#tracks--sandbox-environment)
- [Timeline & Submission Rules](#timeline--submission-rules)
- [Evaluation & Scoring](#evaluation--scoring)
- [Prizes & Special Recognitions](#prizes--special-recognitions)
- [Setup & Workflow](#setup--workflow)
- [Project Structure](#project-structure)
- [Submissions](#submissions)
- [License](#license)

<!-- tocstop -->

## Overview

The **FrontierOR Challenge** (co-organized by FrontierOR, MIT, and Alpha Z; 2,000+ registered participants)
evaluates agentic workflows that automatically design, implement, test, and iteratively improve algorithms
for complex, large-scale operations research (OR) optimization problems.

Problems span **6 application categories** and **5 formulation types**:

- **Application Categories:** Routing; Production & Inventory; Scheduling; Packing & Partitioning;
  Graph & Quadratic Optimization; Network Design & Location.
- **Formulation Types:** Combinatorial; Mixed-Integer; Quadratic; Stochastic; Robust & Bilevel.

Approximately **20%–40%** of Stage 1 problems come from outside the public 180-task FrontierOR benchmark
(either published OR literature not yet in FrontierOR, or original unpublished real-world problems),
and Stage 2 introduces entirely unseen problems and hidden instances.

:point_right: [Back to TOC](#frontieror)

## Tracks & Sandbox Environment

Teams may compete in two separately ranked tracks:

| Feature | Main Track (Champion & Prize Track) | Self-Hosted Track |
| --- | --- | --- |
| **Submission** | Algorithm code (`<slug>/solve.py` + helpers) | Final solution files uploaded within the window |
| **Execution** | Organizer-managed **gVisor** sandbox (network-isolated) | Participant's own hardware |
| **Resources** | **2 vCPUs**, **4 GB RAM**, max **4 MB** archive | Unrestricted |
| **Dependencies** | **Open-source only** (pre-installed base + up to 50 PyPI packages via `frontieror.toml`) | Any software, including commercial solvers (Gurobi, CPLEX, MOSEK, etc.) |
| **Awards** | Overall Champion & $21,000 prize pool | Separate ranking & Stage 2 finalist path |

### Main Track Sandbox Details

- **Isolation & Limits:** gVisor container, `--network none`, **2 vCPUs**, **4 GB RAM**, strict per-instance
  time limit (typically 60 s). Any timeout, OOM, crash, or infeasible/missing output scores **0** on that
  instance (even if a solution file was partially written before timeout).
- **Pre-installed Python Environment:** Python 3.14 (algorithms) / 3.12 (checkers) with `numpy`, `scipy`,
  `pandas`, `networkx`, `ortools`, `pulp`, `highspy` (HiGHS), and `pyomo`.
- **Extra Dependencies:** Up to **50 open-source PyPI packages** (e.g., `numba`, `pyscipopt`, `cvxpy`, etc.)
  may be declared in `frontieror.toml`. Commercial solvers are strictly prohibited on the Main Track.
- **Archive Structure:** `.zip`, `.tar`, or `.tar.gz` (≤ 4 MB), containing one directory per problem slug
  with a `solve.py` entry point (implementing `solve(instance: dict, time_limit_s: int) -> dict` in the
  starter kit harness / CLI contract `--problem <slug> --instance ... --output ... --time-limit ...`).

:point_right: [Back to TOC](#frontieror)

## Timeline & Submission Rules

All official cutoffs use **EST (UTC−5)**; Beijing time (**UTC+8**, +13 h) is listed for convenience.

| Stage | Dates (EST / UTC−5) | Dates (UTC+8) | Details & Submission Rules |
| --- | --- | --- | --- |
| **Testing Stage** | Ends Dec 29, 2026 23:59 (extended) | Ends Dec 30, 2026 12:59 | Practice problems (incl. `barnhart2000`, `cordeau2006`, `fischetti1998`, `nagy2015`, `hoffman1993`, `bodur2017`, plus newly added [`wang2019_lmts`](https://frontieror-challenge.com/problems/wang2019_lmts) & [`stocksim2026`](https://frontieror-challenge.com/problems/stocksim2026)). Up to **4 submissions/day**; unranked. |
| **Stage 1 (Qualification)** | Jan 4 – Jan 29, 2027 (4 weekly rounds) | Jan 4 13:00 – Jan 30 12:59 | **40 problems total** (**10 problems/week**, released Mon 00:00 EST / Mon 13:00 UTC+8; submissions Mon–Fri, **1/day**, max **5/round**, daily reset 00:00 EST, closes Fri 23:59 EST / Sat 12:59 UTC+8). Must generate code via agentic workflows; **manual editing of generated code is allowed**. |
| **Stage 2 Rules Posted** | Feb 1, 2027 (tentative) | Feb 2, 2027 | Exact Stage 2 autonomous agent submission & evaluation procedures announced. |
| **Stage 2 (Finals)** | Feb 8 – Feb 14, 2027 | Feb 8 – Feb 15, 2027 | Finalists selected separately per track from Stage 1 rankings. Submit **autonomous agentic workflows**; evaluated on unseen problems/instances with **zero manual editing or human intervention**. |

- **Community Contributions (Optional):** Registered users may submit one proposal across
  [Call for Problems](https://frontieror-challenge.com/call-for-problems) and
  [Call for Instances](https://frontieror-challenge.com/dashboard/contribute).

:point_right: [Back to TOC](#frontieror)

## Evaluation & Scoring

1. **Feasibility Gate:** Every returned solution is validated by a standalone feasibility checker.
   Infeasible, timed-out, OOM, or missing outputs receive **0**.
2. **Instance Score:** Feasible solutions are scored by a capped objective ratio against a frozen reference
   objective $z^*$ (e.g., $z^*/z$ for positive minimization, $z/z^*$ for positive maximization), averaged
   over all hidden test instances for the problem.
3. **Ranking Score ($S$):** Average problem score across **all** released problems (using the team's best
   completed submission per round); unsubmitted/skipped problems count as **0**.
   - Auxiliary leaderboard diagnostics also report average score on *passed* problems (all private instances > 0)
     and *submitted* problems.
4. **Tie-Breaking — Time Share ($U$):** Equal ranking scores are broken by **lowest average time share**
   (runtime divided by the instance time limit; failed/infeasible/skipped instances default to `1.0`),
   followed by earliest submission timestamp.
5. **Sub-Tracks:** Independent rankings are maintained for each of the 6 application categories and
   5 formulation types.

:point_right: [Back to TOC](#frontieror)

## Prizes & Special Recognitions

Total prize pool: **$21,000** (overall championship prizes are awarded via the **Main Track**):

- **1st Overall (Champion):** $10,000
- **2nd Overall (Runner-up):** $5,000
- **3rd – 6th Overall (Merit Awards):** $1,500 each
- **Special Recognitions:** Sub-track Winners, Best New Problem / Instance Contributions, and Best Write-Up.

:point_right: [Back to TOC](#frontieror)

## Setup & Workflow

Install `pre-commit` hooks locally:

```bash
pre-commit install
```

Standard starter CLI workflow (via `uv`, based on
[`frontieror-challenge-starter`](https://github.com/Alpha-Z-Pte-Ltd/frontieror-challenge-starter)):

```bash
uv run frontieror init                   # Authenticate & download active round problems
uv run frontieror find-algorithms        # Run agentic workflow to generate solve.py per slug
uv run frontieror test --docker          # Validate locally against public instances in Docker sandbox
uv run frontieror submit --wait          # Package, submit, and wait for evaluation score
```

> [!IMPORTANT]
> Never commit `.env` (contains portal API token and LLM keys); keep credentials local and only track `.env.example`.

:point_right: [Back to TOC](#frontieror)

## Project Structure

- [official_starter/](official_starter): git submodule tracking the official
  [`Alpha-Z-Pte-Ltd/frontieror-challenge-starter`](https://github.com/Alpha-Z-Pte-Ltd/frontieror-challenge-starter)
  repository (read-only upstream mirror).
- [sync_official.py](sync_official.py): mirrors `official_starter/toolkit/` into root `toolkit/` and reports
  config-template drift (run after `git submodule update --remote official_starter`).
- [toolkit/](toolkit): synced copy of the official `frontieror` CLI package (do not edit directly).
- [agent/](agent): our agentic workflow package (`entry = "agent:find_algorithm"` in `frontieror.toml`).
- [algorithms/](algorithms): generated per-problem solver packages (`algorithms/<slug>/solve.py`) submitted to the portal.
- [frontieror.toml](frontieror.toml): agent settings and extra Main-track PyPI packages (up to 50).
- [pyproject.toml](pyproject.toml) & [.python-version](.python-version): `uv` workspace configuration (Python 3.14).
- [SUBMISSIONS.md](SUBMISSIONS.md): detailed submission ledger tracking commit hashes, Docker checks, and per-instance scores.
- [.env.example](.env.example): template for local `.env` credentials (`FRONTIEROR_TOKEN`, `DEEPSEEK_API_KEY`, `DASHSCOPE_API_KEY`, `GEMINI_API_KEY`; `.env` is gitignored).

:point_right: [Back to TOC](#frontieror)

## Submissions

Full per-problem and per-instance breakdowns are maintained in [SUBMISSIONS.md](SUBMISSIONS.md).

| # | Stage | Date (UTC+8) | Commit | Submission ID | Status | Score |
| --- | --- | --- | --- | --- | --- | :---: |
| 1 | Testing | 2026-12-27 08:53 | `3562ff7` | `7d5edf82-9f81-45cd-998b-810615e238c7` | `completed` | **`0.8313`** |
| 2 | Testing | 2026-12-27 17:09 | `741a22e` | `36e529dc-f55a-4b67-b375-653677449ec5` | `completed` | **`0.8457`** |
| 3 | Testing | 2026-12-28 14:11 | `4ac6af0` | `251e9aa4-4953-4fcf-80f6-164db352292e` | `completed` | **`0.9915`** |
| 4 | Testing | 2026-12-28 23:41 | `c57b38e` | `0c912feb-4aae-4b4a-8d0a-6a4371e91a8f` | `completed` | **`0.9919`** |
| 5 | Testing | 2026-12-29 00:26 | `9131efb` | `5611a47d-d131-4559-ae2e-d72ff4f88f0b` | `completed` | **`0.9995`** |
| 6 | Testing | 2026-12-29 08:32 | `40226f3` | `3a33b89e-91a5-4715-943e-78ff557e123f` | `completed` | **`1.0019`** |
| 7 | Testing | 2026-12-29 13:08 | `927b4df` | `b76b5d24-4c42-4ee8-b1f2-1394dcd8b8af` | `completed` | **`1.0020`** | `stocksim2026` only (`e14b1a2` + `3b99072` + `6af0256` + `a0c957d`, described below): the coarse-tree MILP, wide trees, huge trees, one coarse child. `stocksim2026` `0.9538 → 0.9541`: `large_1` and `large_2` unchanged to four digits (both on the eight-day path), `large_4` `0.8594 → 0.8603` (its first move in six submissions, a tenth of a percent). The other seven problems unchanged. |
| 8 | Testing | 2026-12-29 14:55 | `a1c4241` | `8fca5e64-3a5a-4020-a1ed-29606b778264` | `completed` | **`0.9838`** | `wang2019_lmts` only: the aggregate MIP's fleet rows as a flow balance on big models, the exact phase long again but killed at `0.615` of the limit. `wang2019_lmts` `0.9530 → 0.8078` (`large_2` lost the root cut round that Submission #4 had run to its end: `0.9636 → 0.6464`; `large_1` `0.9585 → 0.8608`; `large_4` `0.9369 → 0.9161`). The other seven problems unchanged. |
| 9 | Testing | 2026-12-29 20:10 | `a43dc12` | `5210e7c8-6d5b-4610-87de-39ba5d95f268` | `completed` | **`0.9986`** | `stocksim2026` probe only (reverted at once, `8eced02`): plans made worse by a known factor on every shape except the 8-day path of at most 12,000 node-items. `large_1` `1.0177 → 0.9366` (a 9+-day tree), `large_2` and `large_4` unchanged (both 8-day trees of at most 12,000 node-items). `wang2019_lmts` back at `0.9530`. |
| 10 | Testing | 2026-12-29 20:47 | `b4f0a26` | `a6e6c8b4-0fca-4e08-bf2f-77d7d784c686` | `completed` | **`1.0020`** | `stocksim2026` only: the coarse-tree child from 4,500 node-items on, up to eight days. No private instance moved (`large_4` stays `0.8603`: at most 4,500 node-items, most likely). Kept for Stage 1 on the benchmarks. The last Testing submission. |

:point_right: [Back to TOC](#frontieror)

## License

This repository is released under the [MIT License](LICENSE).

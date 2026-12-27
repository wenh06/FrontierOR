# FrontierOR Challenge — Submission Log

Team **Revenger** (`main` track). All timestamps use **UTC+8** (Beijing time).

## Summary

| # | Stage / Round | Submitted (UTC+8) | Commit | Submission ID | Status | Overall Score | Notes |
| --- | --- | --- | --- | --- | --- | :---: | --- |
| 1 | Testing | 2026-12-27 08:53 | `3562ff7` | `7d5edf82-9f81-45cd-998b-810615e238c7` | `completed` | **`0.8313`** | Initial 8 handwritten solvers; `nagy2015` (`1.0392`) and `cordeau2006` (`1.0222`) beat Gurobi; dragged down by `hoffman1993` (`0.1587`), `bodur2017` (`0.7517`), `fischetti1998` (`0.8580`). |
| 2 | Testing | 2026-12-27 17:09 | `741a22e` | `36e529dc-f55a-4b67-b375-653677449ec5` | `queued` | _pending_ | All 8/8 solvers upgraded via multi-stage agent evolution + surgical OR fixes (`fischetti1998` B&C `1.000`, `bodur2017` Benders `~0.999`, `hoffman1993` LP+RC+LNS). Docker `12/12` passed, `117.5 KB` zip. |

---

## Submission #2 — Testing Stage (`36e529dc-f55a-4b67-b375-653677449ec5`)

- **Submitted:** `2026-12-27 17:09 UTC+8`
- **Commit:** `741a22e` (includes `65d32aa` for `wang2019_lmts` and `1894f43` for `agent/`)
- **Status:** `queued` (`347` ahead at upload; quota remaining: `3 / 4` before `2026-12-28 13:00 UTC+8`)
- **Archive:** `117.5 KB` compressed (`python-3.14`, no extra PyPI requirements)

### Local Docker Verification (`uv run frontieror test --docker`, 2 vCPU / 4 GB RAM)

| Problem | Obj | Upgrade Source | Public Docker Result (vs Sub #1 Baseline) | Stress / Key Improvement |
| --- | :---: | --- | --- | --- |
| `barnhart2000` | min | Agent `evolve_r2` (`c04`) | `tiny=64 (0.7s)` | Rescued `stress_large` timeout (`0 → 1.000`) |
| `bodur2017` | min | Agent `benders_highs_exact_anytime` (`c02`) | `large_1=63,775.9 (49.1s)` vs `73,790` (**-13.6%**); `tiny=74,706.1 (3.0s)` vs `75,862` | Fixed Sub #1 Benders cut bug (`large_1 ≈ 0.999`) |
| `cordeau2006` | min | Agent `evolve_r2` (`c06`) | `large_3=243.75 (8.9s)`; `tiny=313.185 (2.6s)` vs `313.808` | Matched `1.000` on `large_3`, faster (`ts=0.088`) |
| `fischetti1998` | max | Sparse HiGHS Branch-and-Cut + VND | `large_1=17,388 (5.1s)` vs `15,106` (**+15.1%**); `tiny=287 (1.0s)` | Exact **`1.0000`** optimum on `large_1` in `5.1s` |
| `hoffman1993` | min | Hoffman-Padberg Preproc + LP/RC-MIP + LNS + CP-SAT | `tiny=16 (0.7s)` | Beat all prior candidates on stress (`med=6,584`, `large=23,730`), fixed 0-based clipping & large-`n` empty-output risk |
| `nagy2015` | min | Agent `highs_flow_pool_lns` (`c02`) | `large_1=13,172 (47.0s)` vs `13,539` (**-2.7%**); `tiny=948 (1.8s)` | Expected `large_1` jump from `1.033` to `~1.06+` |
| `stocksim2026` | min | Agent `evolve_r1` (`c04`) | `tiny=87 (1.0s)` | `stress_large` `-3.8%` and **2.2× faster** |
| `wang2019_lmts` | min | Agent hybrid Treap-ALNS + event-MIP (`c03`, `65d32aa`) | `tiny=14 (0.7s)` | Rescued `stress_large` timeout, `stress_medium` `-22.1%` |

### Online Results

_Pending evaluation._

---

## Submission #1 — Testing Stage (`7d5edf82-9f81-45cd-998b-810615e238c7`)

- **Submitted:** `2026-12-27 08:53 UTC+8` (`2026-12-27T00:53:08Z`)
- **Completed:** `2026-12-27 16:21 UTC+8` (`2026-12-27T08:21:24Z`, ~7.5h total queue + run)
- **Commit:** `3562ff7`
- **Overall Score:** **`0.831265`**

### Per-Problem & Per-Instance Breakdown

| Problem | Problem Score | Instance | Set | Instance Score | Error |
| --- | :---: | --- | :---: | :---: | --- |
| `nagy2015` | **`1.0392`** | `large_instance_1` | public | `1.0330` | — |
| | | `large_instance_2` | private | **`1.0619`** | — |
| | | `large_instance_5` | private | **`1.0165`** | — |
| `cordeau2006` | **`1.0222`** | `large_instance_1` | private | **`1.0329`** | — |
| | | `large_instance_2` | private | **`1.0115`** | — |
| | | `large_instance_3` | public | `1.0000` | — |
| `barnhart2000` | **`0.9968`** | `large_instance_1` | private | `0.9968` | — |
| | | `tiny_instance` | public | `1.0000` | — |
| `stocksim2026` | **`0.9187`** | `large_instance_1` | private | `0.9656` | — |
| | | `large_instance_2` | private | `0.9851` | — |
| | | `large_instance_4` | private | `0.8054` | — |
| | | `tiny_instance` | public | `1.0000` | — |
| `wang2019_lmts` | **`0.9048`** | `large_instance_1` | private | `0.9203` | — |
| | | `large_instance_2` | private | `1.0000` | — |
| | | `large_instance_4` | private | `0.7942` | — |
| | | `tiny_instance` | public | `1.0000` | — |
| `fischetti1998` | **`0.8580`** | `large_instance_1` | public | `0.8688` | — |
| | | `large_instance_2` | private | `0.8387` | — |
| | | `large_instance_3` | private | `0.8773` | — |
| `bodur2017` | **`0.7517`** | `large_instance_1` | public | `0.8636` | — |
| | | `large_instance_2` | private | `0.9839` | — |
| | | `large_instance_5` | private | `0.5195` | — |
| `hoffman1993` | **`0.1587`** | `large_instance_1` | private | `0.3174` | — |
| | | `large_instance_5` | private | **`0.0000`** | `Infeasible: empty required decision witness field(s): selected_rotations` |
| | | `tiny_instance` | public | `1.0000` | — |

### Diagnostic Takeaways

1. **Scoring mechanics confirmed:** Problem score equals the average across **private** instances (`score > 1.0` beats the frozen Gurobi reference).
2. **`hoffman1993` (`0.1587`) caused `-0.105` total drag alone:** Raw HiGHS without preprocessing or LP reduced-cost column subsetting returned an empty solution on `large_instance_5` and a weak incumbent on `large_instance_1`.
3. **`bodur2017` (`0.7517`):** Sign/cut bug in v1 Benders master truncated optimal open sets early (`2.8s` runtime, `73,790` vs `~63,727` reference on `large_1`).
4. **`fischetti1998` (`0.8580`):** Pure heuristics plateaued ~8–13% below optimum on dense integer-distance graphs; sparse undirected HiGHS Branch-and-Cut immediately achieved exact optimum `17,388` (`1.0000`) on `large_1` in `5s`.

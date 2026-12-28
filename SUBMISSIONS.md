# FrontierOR Challenge — Submission Log

Team **Revenger** (`main` track). All timestamps use **UTC+8** (Beijing time).

## Summary

| # | Stage / Round | Submitted (UTC+8) | Commit | Submission ID | Status | Overall Score | Notes |
| --- | --- | --- | --- | --- | --- | :---: | --- |
| 1 | Testing | 2026-12-27 08:53 | `3562ff7` | `7d5edf82-9f81-45cd-998b-810615e238c7` | `completed` | **`0.8313`** | Initial 8 handwritten solvers; `nagy2015` (`1.0392`) and `cordeau2006` (`1.0222`) beat Gurobi; dragged down by `hoffman1993` (`0.1587`), `bodur2017` (`0.7517`), `fischetti1998` (`0.8580`). |
| 2 | Testing | 2026-12-27 17:09 | `741a22e` | `36e529dc-f55a-4b67-b375-653677449ec5` | `completed` | **`0.8457`** | All 8/8 solvers upgraded. Big wins: `bodur2017` (`0.7517 → 0.9996`), `fischetti1998` (`0.8580 → 1.0000`), `nagy2015` (`1.0800`). **Regressions:** `wang2019_lmts` (`0.9048 → 0.6170`, `large_2` `1.0000 → 0.2668`), `stocksim2026` (`0.9187 → 0.9016`). `hoffman1993` still broken (`0.1382`; `large_5` partial cover). |
| 3 | Testing | 2026-12-28 14:11 | `4ac6af0` | `251e9aa4-4953-4fcf-80f6-164db352292e` | `pending` | — | Fixes for the Sub #2 regressions: `wang2019_lmts` (+ Sub #1 aggregate MIP), `stocksim2026` (+ Sub #1 MILP), `hoffman1993` (rewritten around SCIP/CP-SAT/HiGHS child engines). The other five solvers are unchanged from #2. `461` ahead at upload. |

---

## Submission #3 — Testing Stage (`251e9aa4-4953-4fcf-80f6-164db352292e`)

- **Submitted:** `2026-12-28 14:11 UTC+8` (`2026-12-28T06:11:31Z` server-side; `461` ahead at upload, the site estimated ~3,295 min to results)
- **Status:** `pending` (queued). Results are recorded below once the site finishes.
- **Commit:** `4ac6af0` (fixes: `ddba1d0` `hoffman1993`, `068fced` `stocksim2026`, `48d0c17` `wang2019_lmts`); the other five solvers are byte-identical to Sub #2 (`741a22e`).
- **Archive:** `129.3 KB` compressed, 11 files (`python-3.14`, no extra PyPI requirements)
- **Local Docker verification:** `uv run --no-sync frontieror test --docker`: **12/12** public instances passed, objectives identical to Sub #2. Re-checked on the submitted tree at 14:03–14:07 UTC+8: 3 public + 5 heavy synthetic instances, all feasible, slowest 56.4 s of 60 (`hoffman1993` `m3000_d2 = 3,416`, `m3000_d5 = 3,310`; `wang2019_lmts` `A1 = 11,516`, `S2 = 5,869`; `stocksim2026` `stress_large = 8,548,942`).
- **Method:** no LLM calls and no external benchmark data for the Testing problems; every root cause was reproduced on synthetic instances generated from the public `tiny` shapes and the official checkers (`tmp/sub3_fix/`).

| Problem | Root cause (from Sub #2) | Fix | Evidence (synthetic, 60 s, native unless noted) |
| --- | --- | --- | --- |
| `wang2019_lmts` (`0.6170`) | The evolved heuristic skips its own MIP above 2,500 trips, caps ALNS at ~5 s and leaves most of the budget unused; Sub #1's aggregate time-expanded MIP scored `1.0000 / 0.9203` on `large_2 / large_1`, but HiGHS overruns its time limit on 100K+-column models (presolve and the root LP cannot be interrupted: 12 s with no node). | Heuristic pipeline keeps the first 55% of the limit alone; then the Sub #1 MIP (`agg_mip.py`, vectorized, memory-capped) runs in a child with the rest and is killed at the deadline; parent re-verifies both and returns the cheaper. | 14 instances vs Sub #2 solver: better or equal on 9 (`A1` `11,876 → 10,659`, `S4` `23,606 → 20,549`, `C1` `29,477 → 25,339`), worse by 1–7% on 4 — within the solver's own run-to-run noise (`D1` ranges `25,690–29,949`). Docker: `S2` `5,869` 51.1 s; `A1` `10,588` and `11,516` in two runs (its native range is `10,659–11,876`; the MIP child finds nothing on `A1` in either mode, so the spread is the heuristic's own); `F1` 7.9 s. |
| `hoffman1993` (`0.1382`) | The public instance is planted exact cover plus random distractor columns. With distractor ratio ≥ ~1.3 no HiGHS/CP-SAT pipeline finds any cover in a minute, and the old solver then output its preprocessing leftovers (`forced`), i.e. the partial cover seen on `large_5`. | Rewrite: checker-exact parsing → identical-column merge + singleton propagation → residual to killable child engines **SCIP → CP-SAT → HiGHS** (`spp_engines.py`), each streaming covers, parent verifying. Internal deadline `min(T−3, 0.93T)`. | 15 instances: never worse than Sub #2; **`m3000_d2 → 3,416`, `m3000_d5 → 3,310`, `m300_d5 → 413` (old solver: no cover on all three)**; `m3000_d13` 13 s vs 44 s. SCIP was the only engine that found covers in the dense regime. Docker: `m3000_d2` `3,416` 57.6 s, `m3000_d5` `3,310` 57.8 s. |
| `stocksim2026` (`0.9016`) | Each solver wins one private instance (`large_2`: Sub #1 `0.9851` vs Sub #2 `0.8383`; `large_1/4`: the reverse). | Portfolio: evolved solver with 47% of the limit, then the Sub #1 MILP (`v1_milp.py`) in a child with the rest; the cheaper verified plan wins. | Objectives identical to Sub #2 on `tiny` + both stress instances (52–53 s native and Docker): neutral where one solver dominates, best-of-both expected online. |

**What this cannot promise:** the private instance shapes are unknown and the synthetic sets did not reproduce two online symptoms (the `wang2019_lmts` collapse to `0.27` and the "`hoffman1993` feasible but 3× too expensive" `large_1`). All three changes are therefore built to be no worse than the better of Sub #1 / Sub #2 on any instance; the upside is bounded by the per-problem best-of-both oracle, `0.8864` overall (`~0.99` if `hoffman1993` reaches `1.0`).

### Online Results

_Pending. Testing is unranked and closes `2026-12-30 12:59 UTC+8`; if the ~55 h queue estimate holds, this result lands after the window shuts, i.e. no further Testing submission could react to it._

---

## Submission #2 — Testing Stage (`36e529dc-f55a-4b67-b375-653677449ec5`)

- **Submitted:** `2026-12-27 17:09 UTC+8` (`2026-12-27T09:10:37Z` server-side; `347` ahead at upload)
- **Completed:** `2026-12-28 05:31 UTC+8` (`2026-12-27T21:31:33Z`, ~12.4h total queue + run)
- **Commit:** `741a22e` (includes `65d32aa` for `wang2019_lmts` and `1894f43` for `agent/`)
- **Overall Score:** **`0.845677`** (Sub #1: `0.831265`, **`+0.0144`**)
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

Completed with an overall score of **`0.845677`**. Problem score = mean over **private** instances; `Δ` is against the same instance in Sub #1.

| Problem | Problem Score (Δ) | Instance | Set | Instance Score | Δ | Error |
| --- | :---: | --- | :---: | :---: | :---: | --- |
| `nagy2015` | **`1.0800`** (`+0.0408`) | `large_instance_1` | public | `1.0659` | `+0.0329` | — |
| | | `large_instance_2` | private | **`1.1138`** | `+0.0519` | — |
| | | `large_instance_5` | private | `1.0463` | `+0.0298` | — |
| `cordeau2006` | **`1.0303`** (`+0.0081`) | `large_instance_1` | private | `1.0459` | `+0.0130` | — |
| | | `large_instance_2` | private | `1.0147` | `+0.0032` | — |
| | | `large_instance_3` | public | `1.0000` | `0` | — |
| `barnhart2000` | **`0.9988`** (`+0.0020`) | `large_instance_1` | private | `0.9988` | `+0.0020` | — |
| | | `tiny_instance` | public | `1.0000` | `0` | — |
| `stocksim2026` | **`0.9016`** (`-0.0171`) | `large_instance_1` | private | **`1.0069`** | `+0.0413` | — |
| | | `large_instance_2` | private | `0.8383` | `-0.1468` | — |
| | | `large_instance_4` | private | `0.8594` | `+0.0540` | — |
| | | `tiny_instance` | public | `1.0000` | `0` | — |
| `wang2019_lmts` | **`0.6170`** (`-0.2878`) | `large_instance_1` | private | `0.6559` | `-0.2644` | — |
| | | `large_instance_2` | private | **`0.2668`** | `-0.7332` | — |
| | | `large_instance_4` | private | `0.9281` | `+0.1339` | — |
| | | `tiny_instance` | public | `1.0000` | `0` | — |
| `fischetti1998` | **`1.0000`** (`+0.1420`) | `large_instance_1` | public | `1.0000` | `+0.1312` | — |
| | | `large_instance_2` | private | `1.0000` | `+0.1613` | — |
| | | `large_instance_3` | private | `1.0000` | `+0.1227` | — |
| `bodur2017` | **`0.9996`** (`+0.2479`) | `large_instance_1` | public | `0.9983` | `+0.1347` | — |
| | | `large_instance_2` | private | **`1.0036`** | `+0.0197` | — |
| | | `large_instance_5` | private | `0.9956` | `+0.4761` | — |
| `hoffman1993` | **`0.1382`** (`-0.0205`) | `large_instance_1` | private | `0.2764` | `-0.0410` | — |
| | | `large_instance_5` | private | **`0.0000`** | `0` | `Infeasible: Flight leg 0 is not covered: covered 0.0000 times instead of exactly 1; ...` (partial cover) |
| | | `tiny_instance` | public | `1.0000` | `0` | — |

### Diagnostic Takeaways

1. **Net `+0.0144` is driven by three upgrades:** `bodur2017` (`+0.2479`, the Benders fix lifted `large_5` `0.5195 → 0.9956`), `fischetti1998` (`+0.1420`, all three instances at the exact optimum) and `nagy2015` (`+0.0408`). `cordeau2006` and `barnhart2000` held or nudged up.
2. **`wang2019_lmts` regressed hard (`-0.2878`):** the evolved Treap-ALNS + event-MIP solver (`65d32aa`, candidate `c03`) fell to `0.6559` on `large_1` and `0.2668` on `large_2` (Sub #1: `0.9203` / `1.0000`) while improving `large_4` (`0.7942 → 0.9281`). A `0.27` ratio is what a bare constructive solution scores, so the improvement phase most likely never engaged on those instance shapes. This alone costs `-0.036` overall versus Sub #1 and is the largest fixable drag.
3. **`hoffman1993` is still broken (`0.1382`):** `large_5` now returns a *partial* cover (many flight legs covered `0.0000` times) instead of Sub #1's empty witness, so the output path changed but coverage is still not guaranteed; `large_1` slipped (`0.3174 → 0.2764`). Fixing it is worth up to `+0.108` overall.
4. **`stocksim2026` is mixed (`-0.0171`):** `evolve_r1` (`c04`) gained on `large_1` (`+0.0413`) and `large_4` (`+0.0540`) but lost `0.1468` on `large_2`.
5. **Headroom:** taking the better of Sub #1 / Sub #2 per problem gives `0.8864`; with `hoffman1993` at `~1.0` the Testing set is worth `~0.99`.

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

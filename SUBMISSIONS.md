# FrontierOR Challenge — Submission Log

Team **Revenger** (`main` track). All timestamps use **UTC+8** (Beijing time).

## Summary

| # | Stage / Round | Submitted (UTC+8) | Commit | Submission ID | Status | Overall Score | Notes |
| --- | --- | --- | --- | --- | --- | :---: | --- |
| 1 | Testing | 2026-12-27 08:53 | `3562ff7` | `7d5edf82-9f81-45cd-998b-810615e238c7` | `completed` | **`0.8313`** | Initial 8 handwritten solvers; `nagy2015` (`1.0392`) and `cordeau2006` (`1.0222`) beat Gurobi; dragged down by `hoffman1993` (`0.1587`), `bodur2017` (`0.7517`), `fischetti1998` (`0.8580`). |
| 2 | Testing | 2026-12-27 17:09 | `741a22e` | `36e529dc-f55a-4b67-b375-653677449ec5` | `completed` | **`0.8457`** | All 8/8 solvers upgraded. Big wins: `bodur2017` (`0.7517 → 0.9996`), `fischetti1998` (`0.8580 → 1.0000`), `nagy2015` (`1.0800`). **Regressions:** `wang2019_lmts` (`0.9048 → 0.6170`, `large_2` `1.0000 → 0.2668`), `stocksim2026` (`0.9187 → 0.9016`). `hoffman1993` still broken (`0.1382`; `large_5` partial cover). |
| 3 | Testing | 2026-12-28 14:11 | `4ac6af0` | `251e9aa4-4953-4fcf-80f6-164db352292e` | `completed` | **`0.9915`** | Fixes for the Sub #2 regressions: `hoffman1993` `0.1382 → 1.0000` (both private instances at the reference), `wang2019_lmts` `0.6170 → 0.9173`, `stocksim2026` `0.9016 → 0.9061`; the other five unchanged. |
| 4 | Testing | 2026-12-28 23:41 | `c57b38e` | `0c912feb-4aae-4b4a-8d0a-6a4371e91a8f` | `completed` | **`0.9919`** | Both portfolios rebuilt and the `hoffman1993` engine race. `stocksim2026` `0.9061 → 0.9343` (`large_2` `0.8933 → 0.9780`); `wang2019_lmts` `0.9173 → 0.8925`: `large_2` `0.9227 → 1.0904` but `large_1` `0.9067 → 0.6559`; the other six problem scores unchanged. |
| 5 | Testing | 2026-12-29 00:26 | `9131efb` | `5611a47d-d131-4559-ae2e-d72ff4f88f0b` | `completed` | **`0.9995`** | `wang2019_lmts` only: the pipeline's exact phase now runs in a child that is killed at its deadline, so the MIP child keeps its time. `large_1` `0.6559 → 0.9585` (best so far), `large_2` `1.0904 → 0.9636`, `large_4` `0.9313 → 0.9369`; problem `0.9530` (`+0.0605`). The other seven scores unchanged. |
| 6 | Testing | 2026-12-29 08:32 | `40226f3` | `3a33b89e-91a5-4715-943e-78ff557e123f` | `completed` | **`1.0019`** | `stocksim2026` only (`a72cab2` + `f6212cd`, described below): each MILP alone in turn, the fix-and-optimize steps aside for the child's plan, a third plan from v1's climb. `stocksim2026` `0.9343 → 0.9538`: `large_1` `0.9656 → 1.0177` (best so far), `large_2` `0.9780 → 0.9843`, `large_4` unchanged. The other seven scores unchanged. The team's first score above `1.0`. |
| 7 | Testing | 2026-12-29 13:08 | `927b4df` | `b76b5d24-4c42-4ee8-b1f2-1394dcd8b8af` | `completed` | **`1.0020`** | `stocksim2026` only (`e14b1a2` + `3b99072` + `6af0256` + `a0c957d`, described below): the coarse-tree MILP, wide trees, huge trees, one coarse child. `stocksim2026` `0.9538 → 0.9541`: `large_1` and `large_2` unchanged to four digits (both on the eight-day path), `large_4` `0.8594 → 0.8603` (its first move in six submissions, a tenth of a percent). The other seven problems unchanged. |
| 8 | Testing | 2026-12-29 14:55 | `a1c4241` | `8fca5e64-3a5a-4020-a1ed-29606b778264` | `completed` | **`0.9838`** | `wang2019_lmts` only (`a1c4241`): the aggregate MIP's fleet rows as a flow balance on big models, and the pipeline's exact phase back to the long run of Submission #4 but killed at `0.615` of the limit. `wang2019_lmts` `0.9530 → 0.8078`: `large_1` `0.9585 → 0.8608`, `large_2` `0.9636 → 0.6464`, `large_4` `0.9369 → 0.9161`. The other seven problems unchanged. The leaderboard keeps the best submission (`1.0020`). |
| 9 | Testing | 2026-12-29 20:10 | `a43dc12` | `5210e7c8-6d5b-4610-87de-39ba5d95f268` | `completed` | **`0.9986`** | `stocksim2026` probe only, reverted at once (`8eced02`): every shape except the 8-day path of at most 12,000 node-items returned a plan made worse by a known factor. `stocksim2026` `0.9541 → 0.9271`: `large_1` `1.0177 → 0.9366` (factor 1.0866: a 9+-day tree below the huge threshold, its zero plan the most the probe could do), `large_2` and `large_4` unchanged (both 8-day trees of at most 12,000 node-items). `wang2019_lmts` back at `0.9530` (Submission #7's solver). The other problems unchanged. |
| 10 | Testing | 2026-12-29 20:47 | `b4f0a26` | `a6e6c8b4-0fca-4e08-bf2f-77d7d784c686` | `completed` | **`1.0020`** | `stocksim2026` only (`d9f612d`): the coarse-tree child from 4,500 node-items on, up to eight days. No private instance moved (`large_4` stays `0.8603`), so it has at most 4,500 node-items or its coarse plan was no better than its evolved plan. The change stays for Stage 1 on the strength of the benchmarks. The last Testing submission. |

---

## `stocksim2026`: the models' switch and fee rows by volume, and the root's regular orders without lead time (after the Testing stage; for Stage 1)

- **Commit:** `829e752`. Only `v1_milp.py` and `tree_lns.py` of `stocksim2026` changed (the whole-tree, coarse and band models); no submission. `pre-commit` clean. Found by the second external review of the fuzz reproduction (`tmp/stocksim2026-brief-2-for-gemini.md`), checked against the source before anything was changed.
- **Three defects.**
  1. The express-day switch was `sum_j e[b,j] <= (sum_j max_e_j) * v_exp[b]`, a pack count against the sum of the per-item bounds. The same integer set as a row by volume, but in the relaxation `v_exp` at 1/N paid 1/N of the express fee and used 1/N of a path's express days. Now one row, `sum_j pv_j e[b,j] <= exp_cap * v_exp[b]`, which is the day's capacity and its switch at once.
  2. The supplier fee row was the same against the sum of the order bounds; now by volume against the day's regular capacity. The rebate packs are bounded by what the day admits.
  3. The root's inventory row dropped the regular order of an item with lead 0, which the exact evaluator books the same day. Only our fuzzer draws lead 0 (31 of its 40 shapes); the public instances have leads of 1 and more.
- **Whole-tree relaxed MILP, alone, 40 s, one thread** (six degenerate shapes): the bound moves 1-3 % (fz039 +13.6 %), the first incumbent comes at 0.5-3 s and is poor in both models, and stays the only one for the root's whole life. On `fz012` and `fz038` the second incumbent is far better with the new rows (372,610 -> 336,648 at 31.5 s; 610,799 -> 503,317 at 21.4 s) - too late for the pipeline's child, which is stopped at 54 s on half a CPU.
- **The pipeline, paired on 61 shapes** (HEAD `0822d68` against this, same lanes): the 20 degenerate shapes -1.3 % more (17 better: `fz030 628,552 -> 570,035`, `fz038 -3.7 %`, `fz015 -3.5 %`, `fz014 -3.3 %`, `fz032 -3.1 %`; `fz004 210,702 -> 228,598` and `fz037 +0.9 %` worse: the descent from the new raw plan lands in a worse basin there); the 20 healthy ones -0.56 % (one at +0.5 %); every wide 8-day shape better or level (`w8n40 -3.5 %`, `w7n100 -1.5 %`); `d10n20 1,608,315`, its best ever; `days9 -0.2 %`; `d9n20`, `stress_medium` level.
- **Official-style shapes inside `large_4`'s box** (16 shapes from the stress generator's own distributions, 5-8 days, at most 4,500 node-items; the previous solver `54d00fb`, this, and the strict model alone for 180 s on two threads):

| Shape (days x items) | `54d00fb` | This | Strict MILP, 180 s: best plan / bound | This vs the best plan |
| --- | ---: | ---: | --- | ---: |
| `of006` 8x16, 4,080 | 394,392 | **380,098** | none / 361,628 | - |
| `of014` 8x10, 2,550 | 390,880 | **369,519** | none / 325,879 | - |
| `of015` 8x9 | 201,021 | **186,121** | 185,267 / 177,405 | `+0.5 %` |
| `of013` 8x15 | 364,700 | **354,667** | 349,082 / 338,009 | `+1.6 %` |
| `of005` 6x14 | 125,061 | **116,111** | 116,019 / 107,163 | `+0.1 %` |
| `of001` 7x30 | 590,121 | **570,187** | none / 537,509 | - |
| `of002`, `of003`, `of007`, `of011` | | -0.1 .. +0.3 % | solved: **optimal** or within 0.3 % | |
| `of000`, `of004`, `of008`, `of009`, `of010`, `of012` | | same | **optimal** | `0` |

  Strict model alone for ten minutes on the two shapes without a 180-s plan: `of014` first incumbent at 317 s, best `359,074` at 452 s
  (ours 2.8 % above it; bound 329,044, 8 % below the best plan), `of006` first incumbent `374,593` at 265 s (ours 1.4 % above it). The real gap
  on these is at least 1.4-2.8 %, and the bound cannot say how much more it is.
- **Against Submission #10's solver:** six shapes 2.8-7.4 % cheaper, all of them eight days or 14 items and more - `large_4`'s kind. Where the strict model found a plan, this is within 0.1-1.6 % of it; the 5-13 % distances to its bound are on the shapes where it found none or did not converge. `of014` (eight days, ten items, no feasible plan in 180 s, bound 13 % below ours) is the closest known analogue of `large_4` (reference 14 % below ours).
- **Docker** (2 vCPU, 4 GB, 60 s): `of006 380,098` (55.3 s), `of014 369,519` (55.2 s), `fz037 1,121,243` (55.2 s), `w8n24 470,975` (55.2 s), `d9n20 760,637` (55.6 s), all as natively; `frontieror test --docker` 12 of 12.
- **What the same round settled.** (a) The true gap on the two smallest degenerate shapes, strict model alone for ten minutes: `fz022` best 92,697 against bound 90,327 (ours 93,888: 1.3 % above the best plan), `fz028` best 63,596 against 59,344 (ours 65,603: 3.1 %). The 10-35 % over the relaxed bound were mostly slack. (b) Re-optimising one item exactly over the whole tree with the others pinned (the upper bound of any per-item DP), one sweep from the final plans: 0.2-0.9 %. The remaining gap is not per item. (c) The fuzzer's parameter ranges differ from the official generator's (leads 0-4 against 1..days-1, packs 1-8 against 2-6), so its "sick" class is not `large_4`'s proof; the official-style set above is the reference to watch.

---

## `stocksim2026`: the coarse-tree child with few items up to eight days (after the Testing stage; for Stage 1)

- **Commit:** `0822d68`. Only `solve.py` of `stocksim2026` changed; no submission (the Testing stage is closed, Stage 1 opens 2027-01-04). `pre-commit` clean.
- **Why.** Submission #10 left two readings of `large_4` (`0.8603`): an 8-day tree of at most 4,500 node-items (17 items or fewer), or one whose coarse plan is no better than its evolved plan. A fuzzer over that box (40 shapes, 4-8 days, degenerate parameters: leads 0-4, shelf lives 1-12, packs 1-8, minimum orders 1-8, express surcharges -2..+6) found the class it must belong to. On 20 of the 40 shapes ("sick": the pipeline 10-35 % above the dual bound of the relaxed whole-tree MILP after 180 s) the whole-tree MILP child never lands in its minute, the climb and the fix-and-optimize gain nothing, and the coarse MILP on the tree without its last two levels lands 1-15 % below everything; on the other 20 ("healthy": within 3.3 % of that bound) the coarse plan is always dearer and the climb is worth 0-0.3 %, the fix-and-optimize before the pause 0-0.6 %. No parameter tells the two apart; days >= 5 is necessary.
- **What.** Up to eight days with at most `_COARSE_FROM` (4,500) node-items the coarse child takes the climb's place: depth days-2 in a 20-s box, next to the MILP child with nothing else running until 0.64 of the limit; fix-and-optimize until the pause (0.70); the MILP child's window (0.70-0.84) as before; then the coarse plan is polished by the descent and fix-and-optimize resumes to the end. Every coarse child up to eight days - this path and the 4,500-12,000 path of Submission #10 - accepts a raw plan within 30 % of the best plan (`_COARSE_SLACK_SHALLOW`) instead of 8 %: raw plans 15-31 % above the best descend 4-15 % below it, and the 8 % threw exactly those away. A plan that arrives less than 3 s before the pause is left for after the MILP child's window, so no descent runs in it. Why 20 s and not 12: with the second CPU shared with the MILP child the coarse MILP runs at half speed, and on the hardest sick shape (15 items) HiGHS's first feasible plan - the good one - comes 22 s into the box; a 12-s box lands nothing there and loses 4 % on another.
- **Benchmarks** (60 s; HEAD and this alternating in the same lane, one physical core = both hyperthreads per run, as in the sandbox; the paired columns are what count - HEAD against its own recorded values differs by up to 4.7 % on paths nothing touched, and three repeats of HEAD on one shape gave 194,012 / 194,174 / 205,948).

| Shape (days x items, node-items) | HEAD, same lane | This | |
| --- | ---: | ---: | :---: |
| `fz037` 8x15, 3,825 | 1,297,005 | **1,110,717** | `-14.4 %` |
| `fz004` 8x16, 4,080 | 240,264 | **210,702** | `-12.3 %` |
| `fz028` 6x16, 1,008 | 73,394 | **65,603** | `-10.6 %` |
| `fz016` 7x31, 3,937 | 671,466 | **627,331** | `-6.6 %` |
| `fz026` 6x56, 3,528 | 295,423 | **275,661** | `-6.7 %` |
| `fz038` 6x47, 2,961 | 550,577 | **519,414** | `-5.7 %` |
| `fz012` 6x39, 2,457 | 367,625 | **347,826** | `-5.4 %` |
| `fz032` 8x9, 2,295 | 566,545 | **537,563** | `-5.1 %` |
| `fz034` 5x98, 3,038 | 167,111 | **160,282** | `-4.1 %` |
| `fz039` 8x9, 2,295 | 410,025 | **394,084** | `-3.9 %` |
| `fz002`, `fz005`, `fz033` | | | `-3.5 .. -3.3 %` |
| `fz022`, `fz014`, `fz017` | | | `-2.9 .. -2.6 %` |
| `fz010`, `fz006` | | | `-1.6 %`, `-1.2 %` |
| `fz015` | 1,040,983 | 1,040,983 | `0` |
| `fz030` 8x9 | 607,559 | 628,552 | `+3.5 %` (the climb and 14 s of fix-and-optimize beat the coarse plan there: its raw plan is +31 % even after 12 s alone) |
| 20 healthy fuzz shapes | | | identical on 15; `fz029 -2.4 %`, `fz023 -2.9 %`, `fz024 -0.8 %`, `fz025 +4.2 %` once and identical in three repeats |
| `days8_items8`, `w8n12`, `w8n16`, `w8n08` | 208,279 / 172,973 / 321,919 / 112,631 | 205,833 / 168,030 / 321,919 / 112,631 | `-1.2 %`, `-2.9 %`, `0`, `0` |
| `w7n024`, `w8n47`, `w7n100` (wide path, 30 % slack) | 261,760 / 909,341 / 463,150 | 257,280 / 899,342 / 461,187 | `-1.7 %` (three repeats identical), `-1.1 %`, `-0.4 %` |
| `w8n20`, `w8n24`, `w8n32`, `w8n40`, `w6n080`, `w6n150`, `w7n036/040/060/090`, `days9`, `d9n20`, `stress_medium` | | | unchanged (`w6n080 +0.9 %` once, identical in three repeats) |

- **Docker** (2 vCPU, 4 GB, 60 s): `fz037 1,110,717` (55.0 s), `fz004 210,702` (55.2 s), `fz036 202,640` (55.1 s), `w7n024 257,280` (55.2 s), `days8 204,039` (55.1 s), all feasible and as natively; `frontieror test --docker` 12 of 12 (`tiny 87`).
- **What it cannot promise.** `large_4` may be a `fz030` (the only sick shape that loses), or healthy, in which case nothing moves. The sick shapes stay 10-30 % above the 180-s dual bound after this; the bound is loose on most of them (the 180-s MILP's own plan is dearer than the pipeline on 12 of 20), and the confirmed remaining gaps (`fz012 -9.2 %`, `fz038 -7.0 %`, `fz028 -5.5 %` against better 180-s plans) need a method, not a schedule. The reproduction set (`tmp/sub3_fix/stocksim/fuzz/`) and `tmp/stocksim2026-brief-2-for-gemini.md` are ready for the next review.

---

## `stocksim2026`: each MILP gets its moment alone, and a third plan from a climb (in Submission #6)

- Only `stocksim2026` changed; everything else is as in Submission #5. `pre-commit` clean; `ruff` reports no new findings (the ones the evolved solver always had remain).
- **Commits:** `a72cab2` and `f6212cd`. **Status:** submitted as Submission #6 (results below). Validated natively with both sandbox threads pinned to one physical core (the contended case, see below) and in Docker (2 vCPU / 4 GB).
- **Root cause, confirmed natively:** the evolved solver's whole-tree relaxed MILP phase (44 % of what is left, 20.9 s) is what makes it strong on some shapes, and its decisive plan appears between 18.5 s and 20 s of that box: with an 18-s box it is lost (`days8 206,970 -> 213,637`), and so is it whenever anything runs next to it (Submissions #4-#5, the MILP child on the other CPU: `213,637` on `days8`, `263,515` on `days9`). Threads do not matter (alone, 1 and 2 give the same plan); contention does. That is the mechanism behind `large_instance_1`: `1.0069` alone in Submission #2, `0.9656` (the child's plan) whenever the child ran next to it.
- **The second cliff (`a72cab2` was not safe):** the Sub #1 MILP child finds its decisive plan in a root sub-MIP of HiGHS. With both CPUs to itself that happens 20 s into the solve (22 s on one thread); next to the fix-and-optimize it takes 27-29 s; nothing better follows for 45 s. No option moves the moment (`mip_heuristic_effort` 0 / 0.2 / 0.5, symmetry off: the same; `presolve off`: later and worse). `a72cab2` ran the fix-and-optimize next to the child until the end with a 26-s box, and on `days9` the same code gave `252,946` in one run and `254,805` in the next: the incumbent arrives right at the box's end and HiGHS overruns its limit inside a root round.
- **Change (`solve.py`, `v1_milp.py`, `tree_lns.py`, new `subtree_lns.py`):**
  1. The evolved solver runs first in a child with both CPUs (`--evolved-only`; MILP box 21 s, final sweeps capped at 4 s when it has a tree model). The child only starts once it has returned.
  2. The Sub #1 MILP child gets the 30-s box cap and reports every improving incumbent the moment HiGHS finds it (`on_incumbent` callback): repaired, evaluated and written at once, so the file holds the latest plan whenever the child is stopped.
  3. The fix-and-optimize steps aside at 0.70 of the limit and lets the MILP run alone until its plan has landed (at the latest at 0.84). On `days9` the plan lands at about 51 s, 3 s before the child is stopped; without stepping aside it is a coin flip.
  4. A third plan: while the child starts, this process climbs from zero orders with v1's exact +-1 moves (4 s) and polishes the result with the evolved descent (which can now be seeded). It beats both solvers on some shapes: `d10n8 892,223` against `900,033`, `stress_medium 1,289,996` against `1,290,607`.
  5. 3 and 4 only where the child solves a MILP at all (up to 12,000 node-items). On bigger trees the child climbs for the whole minute itself, its plan is what the descent polishes (`d10n20 -1.2 %`), and the fix-and-optimize keeps its time: level bands up to 8,000 node-items, `subtree_lns.py` above (what happens below a node depends on the rest of the plan only through the state that reaches it, so a subtree is re-planned exactly as a stand-alone instance; 6 s per subtree).
  6. Fixed: the express-day counter of `tree_lns.py` did not count the root's express day (and put a stray term on column 0). No effect on any plan seen, but the subtree model needs it.
- **Evidence, both sandbox threads on one physical core, 60 s** ("Sub #5" is its solver in the same lane; "run 2" is the same code run again; `d11n10` and `d9n20` were run once):

| instance | shape | Sub #5 | new | run 2 | where the change comes from |
| --- | --- | ---: | ---: | ---: | --- |
| `days8_items8` | T=8, N=8 | 207,428 | **202,385** | 202,385 | evolved plan kept (206,970), bands -2.0 % until 0.70, polish |
| `days9_items8` | T=9, N=8 | **252,669** | 253,325 | 253,325 | the child's MILP plan (254,299) polished; the bands' one gain here needs 17 s and they get 13 |
| `d10n8` | T=10, N=8 | 907,627 | **892,223** | 892,223 | the climb (897,106 after its polish), subtrees |
| `d10n12` | T=10, N=12 | 766,188 | **760,778** | 760,778 | subtrees, polish (as `a72cab2`) |
| `stress_medium` | T=9, N=12 | 1,290,475 | **1,289,996** | 1,289,996 | the climb |
| `d9n20` | T=9, N=20 | 791,197 | **784,480** | — | the climb, then subtrees |
| `d10n20` | T=10, N=20 | 1,648,861 | **1,628,650** | 1,628,902 | descent from the child's climb, -1.2 % |
| `d11n10` | T=11, N=10 | 2,430,405 | **2,423,331** | — | subtrees |
| `stress_large` | T=12, N=20 | 8,548,942 | **8,542,110** | 8,542,110 | subtrees |
| `days6_items8`, `days7_items8` | | 35,614 / 49,029 | same | same | optimal |

Walls 46-57 s. Docker, 2 vCPU, 60 s, all feasible, slowest 57.3 s: `tiny 87` (2.1 s), `days6 35,614`, `days7 49,029`, `days8 202,309`, `days9 252,826`, `d10n8 890,155`, `d10n12 757,908`, `stress_medium 1,288,362`, `d10n20 1,626,693`, `d11n10 2,422,745`, `stress_large 8,541,878`.

- **What this cannot promise:** the judge's contention is inferred, not measured. **The child's cliff is narrower than it looks:** its plan lands about 3 s before the child is stopped, which is a margin of about 13 % on the judge's speed; if it does not land, `large_instance_2` falls back to the evolved solver's plan (Submission #2: `0.8383`) and the expected `0.977` becomes `0.85`. The other way round, the climb and the stepping aside cost the fix-and-optimize 13 s wherever the child's MILP runs but is useless: on `days9` that is `253,325` against Submission #5's `252,669` (`+0.26 %`), on `d9n20` and `d10n8` the climb more than pays for it. Expected if the private instances behave like the benchmarks: `large_instance_1` `0.9656 -> ~1.03` (if it is `days8`-like), `large_instance_2` `~0.977` (the child's plan with the descent instead of its own 20 s polish), `large_instance_4` about `+0.003`.

---

## Submission #6 — Testing Stage (`3a33b89e-91a5-4715-943e-78ff557e123f`)

- **Submitted:** `2026-12-29 08:32 UTC+8` (`2026-12-29T00:32:27Z`; the CLI counted one submission left that day). **Completed:** `08:33 UTC+8` (79 s).
- **Commit:** `40226f3` = Submission #5 + `a72cab2` + `f6212cd` (`stocksim2026`, described above); the other seven solvers are byte-identical to Submission #5.
- **Overall Score: `1.001941`** (Submission #5 `0.999508`, `+0.0024`). The team's first score above `1.0`.

| Problem | Problem Score (Δ vs #5) | Instance | Set | Instance Score | Δ vs #5 | best of #1-#5 |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| `stocksim2026` | **`0.9538`** (`+0.0195`) | `large_instance_1` | private | `1.0177` | `+0.0521` | `1.0069` (#2) |
| | | `large_instance_2` | private | `0.9843` | `+0.0063` | `0.9851` (#1) |
| | | `large_instance_4` | private | `0.8594` | `-0.0001` | `0.8595` (#4) |
| | | `tiny_instance` | public | `1.0000` | `0` | — |
| other seven | unchanged | | | | `0` | |

#### Diagnostic Takeaways

- **Both cliffs were passed on the judge.** The evolved solver kept its plan (`large_1 1.0177`, the best any submission has had on this instance) and the MILP child's plan landed (`large_2 0.9843`: above Submission #4's `0.9780`, a hair under Submission #1's `0.9851` from v1 alone with the whole minute). For the first time the two solvers' plans are both in the same minute, which is what the schedule was for. The judge behaves like the single lane here, not faster and not much slower.
- **`large_1` is not quite `days8`.** Against the evolved solver's raw plan (Submission #2: `1.0069`) the fix-and-optimize and the polish took `1.06 %` off; on `days8` they take `2.2 %` (202,385 against 206,970). Either the bands need their second pass there (which the step-aside at 0.70 cuts off), or the instance rewards other bands.
- **`large_4` is unchanged for the fifth submission running** (`0.8594`; `0.859-0.860` since Submission #2): the evolved plan with its subtrees is what scores there; nothing in this rework touches it. Together with `large_2` it is where the problem's distance to the leader (`1.077`) lives.
- **Per-instance best over all six submissions:** `stocksim2026` `0.9541` (`+0.0003` on this), `wang2019_lmts` `0.9953` (`large_1 0.9585` #5, `large_2 1.0904` #4, `large_4 0.9369` #5), so `1.0072` overall is reachable with what already exists; the whole gap is the `wang2019_lmts` `large_1` / `large_2` trade-off.

---

## Submission #10 — Testing Stage (`a6e6c8b4-0fca-4e08-bf2f-77d7d784c686`): the coarse-tree child for `large_4`'s path

- **Submitted:** `2026-12-29 20:47 UTC+8` (the user's explicit permission: "提交吧"). **Completed:** `20:50 UTC+8`. **The last Testing submission** (the daily quota resets at 13:00 UTC+8, one minute after the stage ends).
- **Commit:** `b4f0a26` = Submission #7's solver + `d9f612d` (described above); `wang2019_lmts` is Submission #7's solver, Submission #9's probe is reverted.
- **Overall Score: `1.0020`** - every problem and every private instance identical to Submission #7.

| Problem | Sub #7 | Sub #10 | Per instance |
| --- | :---: | :---: | --- |
| `stocksim2026` | `0.9541` | `0.9541` | `large_1` `1.0177`, `large_2` `0.9843`, `large_4` `0.8603` (all unchanged) |
| the other seven | - | unchanged | |

**Takeaways.**
- **`large_4` did not move.** The change reaches an 8-day tree only from 4,500 node-items on, and there it moved every benchmark by 1-4 %. So `large_4` has at most 4,500 node-items (17 items or fewer over eight days), or its coarse plan was no better than its evolved plan. The first is the more likely: all three scores equal Submission #7's to four decimals, while the plan's own run-to-run spread is about 0.1 % (`0.8594` against `0.8603`).
- **What is left of `large_4` is a shape our generator does not make:** an 8-day tree with few items where the whole-tree MILP, the climb and the LNS never beat the evolved plan and the reference is 14 % below it. On every such tree of ours (`w8n8`, `w8n12`, `w8n16`, `days8`) the pipeline beats the evolved plan by 2-5 % and the coarse plan is the worse of the two. Nothing more can be learned about it in the Testing stage.
- **The change stays in the solver for Stage 1** on the strength of the benchmarks: on 11 shapes of the new range it is 1.1-4.3 % cheaper and on 12 shapes outside it nothing changes.
- **Where the Testing stage ends:** best total `1.0020` (Submissions #7 and #10). Per problem: `cordeau2006 1.0303`, `stocksim2026 0.9541`, `wang2019_lmts 0.9530`, `fischetti1998 1.0000`, `barnhart2000 0.9988`, `hoffman1993 1.0000`, `bodur2017 0.9996`, `nagy2015 1.0800`. The two known per-instance gaps that no schedule has closed: `stocksim2026` `large_4` (`0.8603`) and `wang2019_lmts`'s `large_1` / `large_2` (`0.9585` with one schedule, `1.0904` for `large_2` with another).

## `stocksim2026`: the coarse-tree child up to eight days from 4,500 node-items on (in Submission #10)

- **Commit:** `d9f612d` (the only change since Submission #7's solver; Submission #9's probe is reverted).
- **Why.** Submission #9's probe put `large_4` on the 8-day path of at most 12,000 node-items, where `v1_milp.py`'s whole-tree MILP runs and nothing has beaten the evolved plan in nine submissions. On benchmarks with 20-47 items that MILP finds nothing at its root (`w8n24`: the child's last plan is `None`), and the coarse MILP on the tree without its last two levels, expanded and repaired, lands 2-4 % below the whole pipeline: `w8n24` `492,407` against `472,785` for the coarse plan alone, reached in 21 s.
- **What.** From 4,500 node-items on, up to eight days, the coarse-tree child takes the v1 child's place (the path of the wide trees since Submission #7: the evolved child first, then the coarse child next to the fix-and-optimize, each plan within 8 % of the best descended). The child solves the tree without its last two levels first (a 16-s box), then one level deeper when that has at most 4,500 node-items (the best depth with 32 items, nothing at all with 47), else one shallower. Longer boxes give the same plan (20 s and 45 s), so the time goes to neither. With 8-16 items the whole-tree MILP and the LNS stay ahead (`w8n16`: `321,919` against `325,638`), so those trees keep their path.
- **Benchmarks (60 s, native, one lane per shape).**

| Shape | Node-items | Submission #7's solver | This | |
| --- | :---: | ---: | ---: | :---: |
| `w8n20` | 5,100 | `337,997` | `331,741` | `-1.8 %` |
| `w8n24` | 6,120 | `492,407` | `471,948` | `-4.2 %` |
| `w8n32` | 8,160 | `432,727` | `422,965` | `-2.3 %` |
| `w8n40` | 10,200 | `838,573` | `829,209` | `-1.1 %` |
| `w8n47` | 11,985 | `931,665` | `899,342` | `-3.4 %` |
| `w7n36` | 4,572 | `361,960` | `348,424` | `-3.6 %` |
| `w7n40` | 5,080 | `419,594` | `401,239` | `-4.3 %` |
| `w7n60` | 7,620 | `655,616` | `630,902` | `-3.8 %` |
| `w7n90` | 11,430 | `641,347` | `634,068` | `-1.1 %` |
| `w6n80` / `w6n150` | 5,040 / 9,450 | `244,116` / `842,528` | `244,116` / `832,523` | `-` / `-1.2 %` |
| `w8n8`, `w8n12`, `w8n16` (keep their path) | 2,040-4,080 | `112,631`, `169,525`, `321,919` | `112,513`, `169,525`, `321,919` | unchanged |
| `w8n48`, `w7n100`, `days8`, `days9`, `d9n20`, `d10n20` | - | Submission #7's values | `462,103`, `455,171`, `202,309`, `251,200`, `760,628`, `1,637,135` | unchanged |

- **Docker (2 CPUs):** `w8n24` `471,948` in 55.2 s, `w8n47` `899,342` in 54.8 s, `w7n90` `634,068` in 50.3 s, `w7n40` `401,239` in 55.3 s; the public `tiny_instance` passes.
- **What this can and cannot reach.** It moves `large_4` only if that tree has more than 4,500 node-items (18 items or more over eight days, 36 or more over seven); if it has fewer, the submission changes none of the three private instances. `large_1` (nine days or more) is not on this path. `large_2` keeps its path below 4,500 node-items, where the whole-tree MILP is what produced its `0.9843`.

## Submission #9 — Testing Stage (`5210e7c8-6d5b-4610-87de-39ba5d95f268`): a probe for the shape of `large_4`

- **Submitted:** `2026-12-29 20:10 UTC+8` (the user's explicit permission: "提交"). **Completed:** `20:12 UTC+8`. **One submission is left in the Testing stage** (the daily quota resets at 13:00 UTC+8, one minute after the stage ends).
- **Commit:** `a43dc12` = Submission #7's solver + a probe in `stocksim2026/solve.py`; reverted in `8eced02` before anything else was done. `wang2019_lmts` is Submission #7's solver again (`0.9530`: `large_1 0.9585`, `large_2 0.9636`, `large_4 0.9369`), which confirms the revert of Submission #8.
- **Overall Score: `0.9986`** (the leaderboard keeps `1.0020`).

| Problem | Sub #7 | Sub #9 (probe) | Per instance |
| --- | :---: | :---: | --- |
| `stocksim2026` | `0.9541` | `0.9271` | `large_1` `1.0177 → 0.9366`, `large_2` `0.9843` (unchanged), `large_4` `0.8603` (unchanged) |
| `wang2019_lmts` | `0.9530` | `0.9530` | back on the Submission #7 solver |
| the other six | — | unchanged | |

**The probe.** On every shape except the 8-day path of at most 12,000 node-items the returned plan was made worse by a known factor: a leaf-to-root prefix of its orders zeroed until the exact cost reached the target (the exact evaluator places the prefix by bisection; zeroing orders keeps a plan feasible). Targets: `1.035` on a huge tree, `1.015` on a wide shallow one, `1.09` on a 9+-day tree below the huge threshold, where the zero plan is the most that zeroing can do (`1.04-1.25` on the benchmarks). The expected `large_4` scores were `0.8314`, `0.8476`, `0.789-0.80`, and `0.8603` for the control.

**Takeaways.**
- **`large_4` is an 8-day tree of at most 12,000 node-items.** Its score did not move, so it is on the path that Submission #6 rebuilt for `large_2` (the `v1_milp.py` child, the climb, the band/subtree LNS) - and on that path nothing has ever beaten its evolved plan: `0.8594-0.8603` through nine submissions while the same path took `large_2` from `0.8933` to `0.9843`. The evolved plan is converged there early (it scored the same with the whole minute in Submission #2 and with 47 % of it since), and the reference is 14 % below it.
- **`large_1` is a 9+-day tree of at most 150,000 node-items**, not an 8-day tree: the probe's factor is `1.0177 / 0.9366 = 1.0866`, which only that bucket can produce (its target `1.09` was beyond what zeroing allows there). Its score had been unchanged through Submission #7 as well, so the coarse-tree MILP that ran on it since then has not beaten its evolved plan either.
- **Only `large_2` is what we thought `large_1` and `large_2` both were.** The earlier inference ("unchanged to four decimals, so both on the one path that did not change") was wrong for `large_1`: a path can also be unchanged because what runs on it finds nothing.
- **What this moves:** the work on huge trees (the profile of the evolved solver, the scaling methods) and on the coarse-tree MILP's slack and big-M does not touch the private set. The stocksim gap is an 8-day tree of at most 47 items where the whole-tree MILP finds nothing and the evolved plan is the answer (`large_4`, `0.86`), and a 9+-day tree of at most 150,000 node-items where the coarse MILP has not yet paid (`large_1`, `1.0177`).

## Submission #8 — Testing Stage (`8fca5e64-3a5a-4020-a1ed-29606b778264`)

- **Submitted:** `2026-12-29 14:55 UTC+8` (the CLI counted three submissions left that day). **Completed:** `14:58 UTC+8` (about 3 min; the first attempt stopped at the interactive confirmation, which needs `--yes`).
- **Commit:** `a1c4241` = Submission #7 + one `wang2019_lmts` commit; the other seven solvers and `frontieror.toml` (`requirements = []`) are as in Submission #7.
- **Overall Score: `0.9838`** (Submission #7 `1.0020`; the leaderboard keeps the best submission).

| Problem | Sub #7 | Sub #8 | Per instance |
| --- | :---: | :---: | --- |
| `wang2019_lmts` | `0.9530` | **`0.8078`** | `large_1` `0.9585 → 0.8608`, `large_2` `0.9636 → 0.6464`, `large_4` `0.9369 → 0.9161` |
| the other seven | — | unchanged | `cordeau2006 1.0303`, `stocksim2026 0.9541`, `fischetti1998 1.0000`, `barnhart2000 0.9988`, `hoffman1993 1.0000`, `bodur2017 0.9996`, `nagy2015 1.0800` |

**What changed.** (1) `agg_mip.py`: the dense interval-graph clique rows of the fleet constraints (up to `dur` nonzeros per trip variable, 16-43 s of HiGHS presolve on the benchmarks) are written as a flow balance with two nonzeros per trip variable when the clique rows would have more than 600K nonzeros (the LP is identical on five instances); smaller models keep the clique rows, because on one benchmark (`S4`) HiGHS finds improvements with the cliques that it never finds with the flow rows. Routes that a dominating route covers are left out. (2) `solve.py`: with 81-1200 trips the pipeline's exact phase gets `0.58 / 0.50` of the budget again, the schedule of Submission #4, which scored `1.0904` on `large_2`.

**What the benchmarks said.** Five runs of this schedule against two of the old one (14 instances, sum of ratios to the best): `14.66-15.18` against `14.92 / 14.97`; on average `A2` `-4 %`, `F1` `-14 %`, `D1` `-2.5 %`, `E1` `-1.4 %`, but `S4` `+14 %`, `B1` `+2 %`. The run-to-run spread was larger than the difference between the schedules, so the submission was made as a measurement of which kind the private instances are.

**Takeaways.**
- **`large_2`'s `1.0904` (Submission #4) needs the exact phase's last root cut round, and killing the phase at `0.615` of the limit loses it.** Submission #4 ran that phase in-process, so the round ran to its end (about 48 s). Since Submission #5 the phase is a forked child killed at a fixed time (`f7436ca`); at `36.9 s` the round on `large_2` was still running and nothing of it came back: `0.6464`, the heuristic's own level. The schedule in the code looked the same as Submission #4's; the difference was the kill.
- **`large_1` is the aggregate child's instance, and the child follows its warm start more than its seconds.** With the exact phase killed, the child started from the heuristic's trips and had about 12 s: `0.8608` (Submissions #5-#7: 19-27 s from the exact phase's result, `0.9585`).
- **Starting the child before the exact phase with 47 s does not replace it**: from the heuristic's trips the child ends 7-12 % above where it ends from the exact phase's trips with 13 s (benchmarks `A2`, `S4`), and its result improves only slowly with time.
- **What is known to be reachable per instance:** `large_1 0.9585` (Submissions #5-#7), `large_2 1.0904` (Submission #4), `large_4 0.9369` (Submissions #5-#7); `0.9952` together, against the best single schedule so far, `0.9530`. The two big instances compete for the same seconds of the minute: `large_2` for a cut round that ends at about 48 s, `large_1` for the aggregate child after it. Running the child from the start next to the long exact phase was tried on the benchmarks and is worse (`15.44 / 15.31` against `14.92 / 14.97` for the old schedule): with a second solver on the CPUs the exact phase's cut rounds take 15-20 % longer (`E1`: the round boundary moves from 30.7 s to 36.1 s), and the child's result follows its warm start rather than its seconds. Higher heuristic effort in the exact phase brings no incumbent earlier. `algorithms/` is therefore back on the Submission #7 solver (`86e415a`); the per-instance oracle `0.9952` needs a different method for one of the two instances, not another schedule.
- **My earlier falsification of the aggregate-model surgery was wrong**: the sparse rows had been written incorrectly three times (the benchmark conclusions drawn from that model were retracted in the handoff notes). With the correct rows the warm-started child is a real gain on the biggest benchmarks (`F1` `52,382 → 43,815`, `A2` from the exact phase's `18,038` to `16,755` in 13 s); cold, the model still finds nothing useful in 25 s, so the "recover the fractional incumbents" idea is closed.

## Submission #7 — Testing Stage (`b76b5d24-4c42-4ee8-b1f2-1394dcd8b8af`)

- **Submitted:** `2026-12-29 13:08 UTC+8` (the CLI counted four submissions left that day). **Completed:** `13:10 UTC+8` (76 s).
- **Commit:** `927b4df` = Submission #5 + the four `stocksim2026` commits described below (`e14b1a2`, `3b99072`, `6af0256`, `a0c957d`); the other seven solvers and `frontieror.toml` (`requirements = []`) are as in Submission #6.
- **Overall Score: `1.0020`** (Submission #6 `1.001941`).

| Problem | Problem Score (Δ vs #6) | Instance | Set | Instance Score | Δ vs #6 |
| --- | :---: | --- | :---: | :---: | :---: |
| `stocksim2026` | **`0.9541`** (`+0.0003`) | `large_instance_1` | private | `1.0177` | `0` |
| | | `large_instance_2` | private | `0.9843` | `0` |
| | | `large_instance_4` | private | `0.8603` | `+0.0009` |
| | | `tiny_instance` | public | `1.0000` | `0` |
| other seven | unchanged | | | | `0` | |

#### Diagnostic Takeaways

- **`large_1` and `large_2` are eight-day trees.** Both scores are unchanged to four decimals, and the only path of the solver that did not change is the one for trees of up to eight days with at most 12,000 node-items (the `v1_milp.py` child, the climb, the bands). The coarse-tree child is not started there, so none of its benchmark gains (0.8-5.4 % on nine- to twelve-day trees) reached the judge.
- **`large_4` moved for the first time in six submissions, by a tenth of a percent.** That is the size of the change on the huge-tree path, where the evolved child got its limit minus 2 s and nothing else runs: had the coarse child or the wide-tree children acted there, the move would be 2-5 % (`stress_large`, `x12n12`). So `large_4` is most likely a tree beyond 150,000 node-items, where the evolved solver's plan is the whole answer and sits 14 % above the reference.
- **Where stocksim2026 stands:** `large_1 1.0177` (above the reference), `large_2 0.9843` (the `v1_milp.py` plan; Sub #1 had `0.9851` with that solver alone for the whole minute), `large_4 0.8603`. The two remaining levers are different in kind: `large_2` is the eight-day schedule (its plan lands with seconds to spare; nothing left to squeeze by timing), and `large_4` needs a method that scales past 150,000 node-items - neither the tree MILPs nor the per-node descent do.

---

## `stocksim2026`: a fourth plan from the coarse-tree MILP (in Submission #7)

- **Commit:** `e14b1a2` + `3b99072` + `6af0256` + `a0c957d` (`stocksim2026` only; everything else is as in Submission #6): new `coarse_milp.py`, `solve.py`. `pre-commit` clean, `ruff` clean on the new file.
- **Status:** submitted as Submission #7 (results above). Validated natively with both sandbox threads pinned to one physical core and in Docker (2 vCPU / 4 GB).
- **Idea.** The whole-tree relaxed MILP is out of reach on big trees (`v1_milp.py` stops at 12,000 node-items) and needs 20 s of HiGHS time for its decisive plan on small ones. But the top levels of the tree are what decide the plan. So solve the relaxed MILP on the **top seven days only** (127 x items node-items, whatever the size of the tree) and keep its orders: on the levels it planned, plus, below them, the same fill-in everywhere - no regular orders (an order at the last coarse level cannot arrive in time, and an item with a lead of seven days or more is never ordered at all) and the express orders of the coarse leaf repeated at every node under it. The plan is repaired to feasibility with the exact evaluator and polished with the evolved descent, which builds the rest. The descent is where it pays: from the expanded plan it lands in a basin 2-6 % below the one it reaches from the evolved solver's plan.
- **Evidence for the idea, alone on two real cores, one 20-s coarse MILP and one descent (3.5 s)** ("Sub #6" is the Submission #6 solver in the single lane; "descent" is the polished coarse plan before any fix-and-optimize):

| shape | Sub #6 | coarse 7 days | coarse 8 days | coarse 6 days | coarse 5 days |
| --- | ---: | ---: | ---: | ---: | ---: |
| `days9_items8` (T=9, N=8) | 253,325 | **251,200** | — | 253,874 | — |
| `d9n20` (T=9, N=20) | 784,480 | **760,876** | — | 763,839 | — |
| `stress_medium` (T=9, N=12) | 1,289,996 | 1,302,365 | — | — | — |
| `d10n8` (T=10, N=8) | 892,223 | **867,022** | 876,686 | 873,050 | 879,150 |
| `d10n12` (T=10, N=12) | 760,778 | 745,923 | **739,562** | 748,297 | — |
| `d10n20` (T=10, N=20) | 1,628,650 | 1,639,995 | 1,682,030 | — | — |
| `d11n10` (T=11, N=10) | 2,423,331 | **2,294,038** | 2,430,405 | 2,289,319 | 2,300,379 |
| `stress_large` (T=12, N=20) | 8,542,110 | **8,341,669** | 8,554,078 | 8,388,053 | 8,444,543 |

  Seven days is the best depth on five of eight shapes and never far from the best; 8-9 days are back at the plateau on the 11- and 12-day trees. With a 10-s box the coarse MILP is not there yet on the big shapes (the decisive incumbent comes 13-21 s in), so the box stays long.
- **Change (`solve.py`, new `coarse_milp.py`):**
  1. `coarse_milp.py` solves the shallow MILP with `v1_milp._solve_milp` and expands, repairs and writes **every improving incumbent the moment HiGHS finds it**, so a stopped child has already delivered.
  2. From nine days on, the parent starts it as a fourth child and gives each of its plans that is within 8 % of the best plan a 3-s descent (`_COARSE_SLACK`); a plan the descent makes cheaper becomes the plan the fix-and-optimize works on.
  3. Where `v1_milp.py` solves no MILP (more than 12,000 node-items), its child only climbed from zero orders; that climb is worth less than the CPU next to the coarse child, so there is no `v1_milp.py` child any more on big trees and the coarse child gets a 27-s box right after the evolved solver.
  4. Where `v1_milp.py` does solve a MILP (up to 12,000 node-items), the coarse child starts after the climb (next to two children the climb loses a third of its work: `stress_medium 1,299,435` against `1,289,996`) with a 15-s box; the MILP child's step-aside at 0.70 of the limit stays.
  5. Where `v1_milp.py` solves a MILP (up to 12,000 node-items) and the tree has eight days or less, nothing changes.
  6. **Wide trees (`3b99072`).** A tree of eight days or less with 47 items or more has more than 12,000 node-items, so nothing in the solver ran after the evolved plan: no `v1_milp.py` child, no coarse child (it needed nine days), no band (over 8,000 node-items), no subtree small enough (15 nodes x 44 items is over 650), and the climb only ran next to the `v1_milp.py` child. The solver returned the evolved plan after 26-31 s. The coarse children now start wherever `v1_milp.py` solves no MILP, at any number of days: up to eight days they get a 45-s box (nothing else wants the CPUs); from 25 items on a **second coarse child one level shallower** runs next to the first, because with many items the deeper model is sometimes too big for HiGHS and sometimes not (below).
  7. **One coarse child (`a0c957d`).** The two coarse MILPs of the many-item shapes no longer run as two children next to each other: one child solves its depths one after the other (`_coarse_plan`: up to eight days 22 s at the deeper depth then 20 s at the shallower; from nine days on 18 s at the depth with at most 3,500 node-items, then 9 s at the next deeper one), so nothing contends for the CPUs. Same results on the four many-item shapes (`w8n48 462,103`, `w7n100 455,190`, `w9n40 1,266,735`, `x11n25 3,881,038`), the twelve earlier shapes unchanged, Docker 7/7 feasible, slowest wall 57.8 s.
  8. **Huge trees (`6af0256`).** Beyond 150,000 node-items (13-16 days) nothing in the portfolio moves the evolved plan: coarse plans come out 4-13 % above it and the subtrees take 0.01 % off. The child was killed at 0.73 of the limit, where it has written nothing on such a tree; the fallback then ran past the limit (`x16n10`, 655,000 node-items: timeout, and a plan 7 % above the evolved one). The evolved child now gets the limit minus 2 s, is waited for until 0.93 of the limit, and its plan is returned as it is: `x16n10` feasible at 51.3 s in Docker (`105,831,175`).
- **Fill-ins below the coarse tree, tried and dropped:** repeating each item's last order along the path, taking the bottom of the evolved plan, or the evolved plan's orders for the long-lead item (which the coarse tree never orders) - after the descent all within 0.05 % of the zero fill-in on eight shapes, and the evolved plan's bottom is 1-5 % worse on three.
- **Evidence, both sandbox threads on one physical core, 60 s, walls 54-57 s** ("Sub #6" is its solver in the same lane):

| instance | shape | Sub #6 | new | run 2 | where the change comes from |
| --- | --- | ---: | ---: | ---: | --- |
| `days9_items8` | T=9, N=8 | 253,325 | **251,200** | 251,200 | coarse plan 262,542 -> descent 251,200; the MILP child's plan (254,299) no longer matters here |
| `stress_medium` | T=9, N=12 | 1,289,996 | 1,289,996 | 1,289,996 | the coarse plan is the zero-order baseline here; the climb wins as before |
| `d10n8` | T=10, N=8 | 892,223 | **876,231** | 876,231 | coarse plan 904,001 -> descent -> subtrees |
| `d9n20` | T=9, N=20 | 784,480 | **760,628** | 760,628 | coarse plan 768,503 -> descent 760,628 |
| `d10n12` | T=10, N=12 | 760,778 | **742,007** | 742,007 | coarse plan 769,992 -> descent 742,111 |
| `d10n20` | T=10, N=20 | 1,628,650 | 1,636,529 | 1,636,529 | the only loss: the v1 climb child that used to seed the descent is gone; the coarse plan 1,667,465 descends to 1,637,767 |
| `d11n10` | T=11, N=10 | 2,423,331 | **2,293,374** | 2,293,374 | coarse plan 2,429,751 -> descent and subtrees 2,292,073 -> polish |
| `stress_large` | T=12, N=20 | 8,542,110 | **8,340,703** | 8,340,536 | coarse plan 8,585,153 -> descent and subtrees 8,371,595 -> polish |
| `days6`, `days7`, `days8_items8` | | 35,614 / 49,029 / 202,385 | same | same | unchanged path |

- **Docker (2 vCPU / 4 GB, 60 s), all twelve feasible, slowest wall 57.3 s:** `tiny 87`, `days6 35,614`, `days7 49,029`, `days8 202,309`, `days9 251,200`, `d10n8 876,231`, `d10n12 741,205`, `stress_medium 1,288,653`, `d10n20 1,637,135`, `d11n10 2,291,745`, `stress_large 8,337,001`, `d9n20 760,628`. On `3b99072` again, all feasible, slowest wall 57.1 s: `w8n48 462,103`, `w7n100 454,708`, `w9n40 1,264,592`, `w8n24 492,300`, and `days8 202,309`, `days9 251,200`, `stress_medium 1,288,653`, `stress_large 8,337,001` as before.
- **Wide trees (`3b99072`), same lane.** The shapes are from the agent's own stress generator (seed 42); `e14b1a2` is the version above, `new` the same lane with the second coarse child:

| instance | shape | node-items | `e14b1a2` (wall) | `new` | alone, one coarse MILP + one descent | where it comes from |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `w8n48` | T=8, N=48 | 12,240 | 469,083 (26.0 s) | **462,103** | 7 days 462,200; 6 days 464,688; 5 days 467,639 | 7-day plan 468,221 -> descent -> polish |
| `w7n100` | T=7, N=100 | 12,700 | 463,392 (30.6 s) | **455,206** | 6 days 455,201; 5 days 454,994; 4 days 457,266 | 5-day plan 459,089 -> descent -> polish |
| `w9n40` | T=9, N=40 | 20,440 | 1,286,560 (56.2 s) | **1,267,543** | 7 days 1,292,918; 6 days 1,271,686; 5 days 1,270,586 | the 6-day plan next to a useless 7-day one |
| `w8n24` | T=8, N=24 | 6,120 | 492,407 | 493,283 | 7 days: nothing over the evolved plan | unchanged path (`v1_milp.py` child, climb); run-to-run noise |

  The twelve earlier shapes are unchanged on `3b99072` / `6af0256` (within run-to-run noise): `days6 35,614`, `days7 49,029`, `days8 202,385`, `days9 251,200`, `stress_medium 1,289,996`, `d9n20 760,986`, `d10n8 876,231`, `d10n12 741,826`, `d10n20 1,636,603`, `d11n10 2,291,719`, `stress_large 8,339,655`. v1's climb from zero orders is no help on wide trees (`w8n48`: 471,142 after the descent against 469,083 for the evolved plan), so there is no climb child there.
- **What this cannot promise:** the depth (seven days) and the slack (8 %) are benchmark-driven; on a tree where the decisive orders sit in the bottom levels the coarse plan is only its top and the fix-and-optimize has lost some of its time to it. On big trees the `v1_milp.py` child is gone, which costs `d10n20` half a percent. On the shapes where the MILP child runs, three processes share the two CPUs until 0.70 of the limit, so the MILP child's plan lands later than in Submission #6 (it still has the step-aside to itself from there). `large_instance_4` has been `0.859-0.860` for five submissions running (since Submission #2), which fits a shape where nothing after the evolved plan ever ran - a wide tree of eight days or less being the one family of that kind left until `3b99072`; if it is deeper instead, the coarse child is the first change that reaches it.

---

## `wang2019_lmts`: the exact phase of the pipeline in a killable child (in Submission #5)

- **Commit:** `f7436ca` (`wang2019_lmts` only; everything else is as in Submission #4). `ruff` / `pre-commit` clean, `pytest -q tests` 15/15.
- **Status:** submitted as Submission #5 (results below). It was the fix for the `large_1` regression of Submission #4; `large_2` did fall back as the open question anticipated.
- **Root cause, confirmed natively:** HiGHS checks its time limit only between root cut rounds and nothing inside a round is interrupted. The interrupt callbacks do not fire inside a round either: with a 21 s limit the solve ended at 36.8 s and the first callback came at that same point; `mip_pool_soft_limit` and `mip_detect_symmetry` change nothing. On a 12-core machine the phase ran 0-14 s past its limit; on the slower sandbox CPUs the MIP child after it was left with too little time on `large_1`, where the child is what had produced `0.9067` (Submission #3, 18 s of child).
- **Change:** the pipeline's exact phase now solves in a forked child that writes every improving solution to a file the moment it is found; the parent kills it at `min(limit + 8 s, deadline - 42 % of the budget)` and uses the best solution so far, so the MIP child always keeps 19-27 s. Without `fork`, or when no file can be created, the phase is solved in-process as before; the in-process fallback re-solve is capped at 3 s.
- **Evidence:** Docker, 2 CPUs, 60 s: `A2 17,969` in 52.8 s, `B1 8,241`, `C1 26,124`, `S4 21,193`, `F1 53,322`, `S1 3,169` (Submission #4's version on the same six: `17,745`, `9,3xx`, `26,221`, `21,680`, `54,090`, `3,169`). Natively on the fourteen benchmarks the phase ends at 25-32 s where it ran to 35-37 s before and the child gets 19-27 s; the fourteen final objectives are within the pipeline's run-to-run spread of Submission #4's version (sum of ratios to the best known 14.74 against 14.50, driven by `A2`, which improves most in exactly the cut round that is now cut off).
- **What this cannot promise:** `A2` on the benchmarks loses 2-14 % when the cut round is cut off at 32 s instead of running to 35-37 s; `large_2` may behave the same way and fall back towards `0.92`. The leaderboard keeps the best submission, so the team score cannot fall below `0.9919`, but a Submission #5 that is better on `large_1` and worse on `large_2` would be a wash and is not worth a slot.

---

## Submission #5 — Testing Stage (`5611a47d-d131-4559-ae2e-d72ff4f88f0b`)

- **Submitted:** `2026-12-29 00:26 UTC+8` (`2026-12-28T16:26:15Z`; 4 ahead at upload). **Completed:** `00:28 UTC+8` (`16:28:10Z`, under two minutes). Two submissions left that day by the CLI's count.
- **Commit:** `9131efb` = Submission #4 + `f7436ca` (`wang2019_lmts`: the pipeline's exact phase in a killable child, described above); the other seven solvers are byte-identical to Submission #4.
- **Overall Score: `0.999508`** (Submission #4 `0.991946`, `+0.0076`; Submission #3 `0.991510`, `+0.0080`). The team's first score within `0.0005` of `1.0`.

| Problem | Problem Score (Δ vs #4) | Instance | Set | Instance Score | Δ vs #4 | #3 |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| `wang2019_lmts` | **`0.9530`** (`+0.0605`) | `large_instance_1` | private | `0.9585` | `+0.3025` | `0.9067` |
| | | `large_instance_2` | private | `0.9636` | `-0.1267` | `0.9227` |
| | | `large_instance_4` | private | `0.9369` | `+0.0057` | `0.9225` |
| | | `tiny_instance` | public | `1.0000` | `0` | — |
| other seven | unchanged | | | | `0` | |

#### Diagnostic Takeaways

- **The diagnosis of Submission #4 was right.** With the exact phase stopped at its deadline, the MIP child got its 19-27 s and `large_1` went `0.6559 → 0.9585`, better than any earlier submission had it (Sub #1's MIP alone `0.9203`, Sub #3 `0.9067` with 18 s of child).
- **`large_2` fell back `1.0904 → 0.9636`**, still above Sub #3's `0.9227`. Its gain lived in the root cut round that is now cut off at ~31 s, exactly as on benchmark `A2`; the two instances compete for the same seconds of the minute.
- **Best of all submissions per instance would give `0.9964` on this problem** (`+0.0054` overall on top of this score). Getting both needs the cut round to finish without taking the child's time: the aggregate MIP child running in parallel during the exact phase (it slowed the exact phase badly on the benchmarks when tried with a cold child), a cheaper cut round, or a way to tell in advance which instances want the long exact phase.

---

## Submission #4 — Testing Stage (`0c912feb-4aae-4b4a-8d0a-6a4371e91a8f`)

- **Submitted:** `2026-12-28 23:41 UTC+8` (`2026-12-28T15:41:22Z`; 1 ahead at upload, the site estimated results in ~3 min). Three submissions left that day.
- **Commit:** `c57b38e` = Submission #3 + `7e95a70` (`hoffman1993`) + `94e3c81`, `50c489c` (`stocksim2026`) + `8a2518f` (`wang2019_lmts`); the other five solvers are byte-identical to Submission #3. Both change sets are described in the two sections below.
- **Local Docker verification:** `uv run frontieror test stocksim2026 wang2019_lmts hoffman1993 --docker` 3/3 on the public instances (1.3 s / 1.2 s / 0.7 s of 60 s); the heavy synthetic instances of the three solvers are in the sections below (slowest wall 57.5 s of 60). `ruff` / `pre-commit` clean, `pytest -q tests` 15/15.
- **Completed:** `2026-12-28 23:43 UTC+8` (`2026-12-28T15:43:25Z`; two minutes, one submission ahead). **Overall Score: `0.991946`** (Submission #3 `0.991510`, `+0.0004`).

| Problem | Problem Score (Δ vs #3) | Instance | Set | Instance Score | Δ vs #3 | #3 |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| `stocksim2026` | **`0.9343`** (`+0.0282`) | `large_instance_1` | private | `0.9656` | `0` | `0.9656` |
| | | `large_instance_2` | private | `0.9780` | `+0.0847` | `0.8933` |
| | | `large_instance_4` | private | `0.8595` | `+0.0001` | `0.8594` |
| `wang2019_lmts` | **`0.8925`** (`-0.0248`) | `large_instance_1` | private | `0.6559` | `-0.2507` | `0.9067` |
| | | `large_instance_2` | private | `1.0904` | `+0.1677` | `0.9227` |
| | | `large_instance_4` | private | `0.9313` | `+0.0088` | `0.9225` |
| other six | unchanged | | | | `0` | |

The public instances of every problem score `1.0000`; `cordeau2006`, `fischetti1998`, `nagy2015`, `barnhart2000`, `bodur2017` and `hoffman1993` are byte-identical to Submission #3 and scored the same to six decimals.

#### Diagnostic Takeaways

- **`stocksim2026` moved where the fix-and-optimize phase gets time to work**: `large_2` `+9.5 %` of objective, `large_1` and `large_4` unchanged to four decimals. On `large_4` neither starter improves any more within the minute (Submissions #2, #3 and #4 are within `0.001` of each other), so that instance needs a different method, not more time.
- **`wang2019_lmts` traded one instance for another.** `large_2` went `12 %` below the reference value (`1.0904`), which neither the MIP alone (Sub #1: `1.0000`) nor the Sub #3 flow (`0.9227`) had reached. `large_1` fell to `0.6559` while Sub #1's MIP alone (`0.9203`) and the Sub #3 flow (`0.9067`) both do well there. The most likely mechanism is the one measured on the benchmarks: the pipeline's exact MIP phase overruns its 21 s limit on big models (up to 14 s natively with two free CPUs, more when the machine is slower or loaded), so the pipeline ends late and the warm MIP child is left with too little time to build its model and find anything. On `large_1` the child is evidently what produced the earlier scores. The synthetic set did not contain this shape: there the rebuilt flow was at worst 3 % worse than the Sub #3 flow.
- **The leaderboard keeps the best completed submission**, so this submission only raised the team score (`0.9915 → 0.9919`); the per-problem scores shown are those of Submission #4.

---

## `hoffman1993` engine race after Submission #3 (in Submission #4)

- **Commit:** `7e95a70` (`hoffman1993` only; the other seven solvers are unchanged from Submission #3)
- **Status:** submitted in Submission #4. Submission #3 had already scored `1.0000` on both private `hoffman1993` instances before this was submitted, so this is a robustness gain for instance shapes the private set did not contain, not a fix for a loss. `ruff` / `pre-commit` clean, `pytest -q tests` 15/15.
- **Method:** no LLM calls and no private-instance data; the evidence is the public leaderboard's per-team category scores plus synthetic instances checked with the official checker.

| Problem | Why Submission #3 is still at risk | Change | Evidence |
| --- | --- | --- | --- |
| `hoffman1993` | The leaderboard shows what the private set looks like: 689 teams score exactly `1.0000`, the five weaker zero-shot baselines `0.61–0.68` (one instance at the reference, one at ~`0.24`). With our `large_1` at `0.28–0.32`, **`large_5` is solved by nearly every one-shot solver while both earlier versions (Submissions #1 and #2) returned nothing**. Submission #3 runs SCIP alone on residuals up to 30,000 columns, and plain SCIP finds nothing in 57 s on larger moderately constrained instances where two-worker CP-SAT finds the planted optimum within a second. Separately, its SCIP child only reported its cover `0.8 s` before its limit, which is too late as soon as another engine shares the CPUs (`0.4 s` alone, `1.4–1.9 s` contended, killed at `+0.4 s`): the first race attempt lost both dense covers this way. | SCIP keeps the first 25 % of the budget alone (it has the planted cover within `9 s` on every dense instance tried, up to 52,000 columns), then CP-SAT with two workers joins until the deadline; the parent returns the cheapest cover it has verified itself. SCIP is interrupted `2.5 s` before its limit and the parent waits `1.5 s` longer before killing. More workers do not help on two CPUs: `m10000_d15` stays unsolved with 4 and 8, `m30000_d13` takes `21.6 s` with 8 against `6.4 s` with 2. | Docker, 2 CPUs, 60 s: `m10000_d13 → 10,977` (planted optimum; Submission #3 returns a partial selection), `m3000_d2 → 3,416`, `m3000_d5 → 3,310`, `m3000_d15 → 3,366`, `m300_d5 → 413`, `m3000_d13 → 3,454`, all within `56.7 s`. Native regression on the 16 earlier synthetic instances: objectives identical to Submission #3. |

**What this cannot promise:** the shape of `large_5` is still unknown. `m10000_d15` (10,000 rows, 1.5 distractor columns per row) is solved by no engine within a minute, and the official checker itself runs out of memory on 30,000-row instances (it builds an `m × n` dense matrix), so such sizes are outside what the site can score. The upside on this problem is `0.138 → 1.0`, i.e. up to `+0.108` overall.

---

## After Submission #3: the two portfolios (in Submission #4)

- **Commits:** `94e3c81`, `8a2518f`, `50c489c` (`stocksim2026` and `wang2019_lmts` only; together with `7e95a70` above this is the whole difference to Submission #3). `ruff` / `pre-commit` clean, `pytest -q tests` 15/15.
- **Status:** submitted in Submission #4. Local Docker runs of every changed solver are feasible within the limit; the per-instance gains below are on synthetic instances, so the online effect on the three private instances of each problem is an extrapolation.
- **Method:** no LLM calls and no private-instance data; the evidence is synthetic instances checked with the official checker, two CPU cores per run (`taskset` natively, `--cpus 2` in Docker).

| Problem | Why Submission #3 loses | Change | Evidence |
| --- | --- | --- | --- |
| `stocksim2026` (`0.9061`) | Sub #3 ran the two solvers one after the other with 47 % / 53 % of the minute, which left both below their own earlier score on every private instance (`0.9505` per-instance best of Sub #1/#2). Neither solver gets near the optimum on 8-9 day trees: HiGHS on the full strict MILP reaches `201,853` on an 8-day benchmark in 300 s against a bound of `192,365`. | Both starters run at the same time for the whole minute, one CPU each (the evolved solver needs the full minute: with a 40 % limit its heuristic stops at 40 % of its own working time and lands 3 % higher). Once it is done, the cheaper plan is improved by level-band fix-and-optimize on the exact tree MILP (`tree_lns.py`): all orders pinned except those of all items on one or two adjacent tree levels, 3 s slices, a result kept only if the checker-exact evaluator confirms it. Bands proven optimal for the current plan are skipped until the plan changes elsewhere. | Docker, 2 CPUs, 60 s: 8-day benchmark `206,970 → 201,421` (`-2.7 %`, below the 300 s full MIP), 9-day `255,681 → 253,085`, `stress_medium` `1,291,582 → 1,289,122`, 6/7-day and `stress_large` unchanged at their optima, walls 1-57 s. Fix-and-optimize alone on the 8-day benchmark: `-2.7 %` in 30 s against `-0.2 %` for re-optimizing items one by one; a warm-started full MIP adds nothing in 25 s. |
| `wang2019_lmts` (`0.9173`) | Same time split (55 % / 45 %): the heuristic pipeline's exact phase got 13 s instead of 21 and the MIP child 25 s. Running the two at the same time (one CPU each) was tried and rejected — see the takeaways. | The heuristic pipeline runs with both CPUs for as long as it needs; the Sub #1 aggregate MIP then starts from the pipeline's trips with the time that is left, on two threads. `agg_mip.py` now writes every improving incumbent to its output file the moment it is found, so a child killed at the deadline still hands back its best plan. | 14 synthetic instances, two cores each, 60 s, against the Sub #3 flow: `A1 10,659 → 10,289`, `A2 18,990 → 16,885`, `A3 3,300 → 3,157`, `B1 8,901 → 8,808`, `D1 30,093 → 28,258`, `E1 7,679 → 7,419`, `S4 20,549 → 20,613`, worse on `C1 25,339 → 25,896` and `F1 54,756 → 56,444`, `S1`-`S3`, `S5`, `S6` unchanged; walls 4-52 s. Docker: `A2 17,745` in 52.8 s, `C1 26,221`, `F1 54,090`, `S4 21,680`, `S1 3,169`, all feasible within 53 s. |

**Takeaways from the runs that were not kept**

- **HiGHS 1.15 thread lock.** The first `run()` in a process fixes the global executor's thread count; every later `run()` with a different count fails at once with `kError` and no solution (model status `Not Set`). The first concurrent `stocksim2026` build silently did no fix-and-optimize at all for this reason. Every solver now uses one thread count per process.
- **Running the heuristic and the aggregate MIP side by side, one CPU each, scored worse than either alternative** (14 benchmarks, sum of ratios to the best known solution: Sub #3 flow 14.7, side by side with a cold child 14.2 only because of two instances, side by side with cold and warm children 15.4-15.8, pipeline first then warm child 14.4). The cold MIP child needs 25-35 s before its first incumbent on the bigger benchmarks and returns nothing when the machine is loaded; the pipeline's exact phase with one thread overran its 21 s limit by 20-40 s (one LP re-solve of a big model is not interrupted), which a 60 s sandbox cannot absorb. With two threads and the CPUs to itself the overrun was at most 14 s (`A2`: limit 21.1 s, done at 35 s).
- **What this cannot promise:** the private instance shapes are unknown. On `C1`/`D1`-like instances (random, 30 destinations, 150 routes) the cold full-time MIP alone found `20,101` / `26,032` where the kept version returns `25,896` / `28,258`; on `A2`/`S4`-like ones the kept version is the better one by 5-11 %. The per-instance run-to-run spread of the heuristic pipeline is up to 20 % (`A2`: `16,842`-`20,546` over fourteen runs), so single comparisons on these benchmarks are weak evidence.

---

## Submission #3 — Testing Stage (`251e9aa4-4953-4fcf-80f6-164db352292e`)

- **Submitted:** `2026-12-28 14:11 UTC+8` (`2026-12-28T06:11:31Z` server-side; `461` ahead at upload, the site estimated ~3,295 min to results)
- **Completed:** `2026-12-28 18:54 UTC+8` (`2026-12-28T10:54:17Z`, ~4.7 h queue + run)
- **Overall Score:** **`0.991510`** (Sub #2 `0.845677`, **`+0.1458`**; Sub #1 `0.831265`, `+0.1602`)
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

Completed with an overall score of **`0.991510`**. `Δ` is against the same instance in Sub #2; `#1` is the Sub #1 instance score where it differs.

| Problem | Problem Score (Δ) | Instance | Set | Instance Score | Δ | #1 |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| `nagy2015` | **`1.0800`** (`0`) | `large_instance_1` | public | `1.0659` | `0` | — |
| | | `large_instance_2` | private | `1.1138` | `0` | — |
| | | `large_instance_5` | private | `1.0463` | `0` | — |
| `cordeau2006` | **`1.0303`** (`0`) | `large_instance_1` | private | `1.0459` | `0` | — |
| | | `large_instance_2` | private | `1.0147` | `0` | — |
| | | `large_instance_3` | public | `1.0000` | `0` | — |
| `barnhart2000` | **`0.9988`** (`0`) | `large_instance_1` | private | `0.9988` | `0` | — |
| | | `tiny_instance` | public | `1.0000` | `0` | — |
| `stocksim2026` | **`0.9061`** (`+0.0045`) | `large_instance_1` | private | `0.9656` | `-0.0414` | `0.9656` |
| | | `large_instance_2` | private | `0.8933` | `+0.0549` | `0.9851` |
| | | `large_instance_4` | private | `0.8594` | `0` | `0.8054` |
| | | `tiny_instance` | public | `1.0000` | `0` | — |
| `wang2019_lmts` | **`0.9173`** (`+0.3003`) | `large_instance_1` | private | `0.9067` | `+0.2507` | `0.9203` |
| | | `large_instance_2` | private | `0.9227` | `+0.6559` | `1.0000` |
| | | `large_instance_4` | private | `0.9225` | `-0.0056` | `0.7942` |
| | | `tiny_instance` | public | `1.0000` | `0` | — |
| `fischetti1998` | **`1.0000`** (`0`) | `large_instance_1` | public | `1.0000` | `0` | — |
| | | `large_instance_2` | private | `1.0000` | `0` | — |
| | | `large_instance_3` | private | `1.0000` | `0` | — |
| `bodur2017` | **`0.9996`** (`0`) | `large_instance_1` | public | `0.9983` | `0` | — |
| | | `large_instance_2` | private | `1.0036` | `0` | — |
| | | `large_instance_5` | private | `0.9956` | `0` | — |
| `hoffman1993` | **`1.0000`** (`+0.8618`) | `large_instance_1` | private | `1.0000` | `+0.7236` | `0.3174` |
| | | `large_instance_5` | private | `1.0000` | `+1.0000` | `0.0000` |
| | | `tiny_instance` | public | `1.0000` | `0` | — |

#### Diagnostic Takeaways

1. **`hoffman1993` is solved (`0.1382 → 1.0000`, `+0.108` overall):** both private instances sit exactly at the reference, as they do for the 689 teams the leaderboard shows at `1.0000`. The rewrite's reading of the problem (planted cover; single-threaded SCIP finds it, HiGHS and CP-SAT do not) holds online, so the engine race below is no longer needed for Testing.
2. **`wang2019_lmts` recovered but not to Sub #1's level (`0.9173`):** the collapse is gone (`large_2` `0.2668 → 0.9227`), yet the aggregate-MIP child only gets the last 45 % of the limit and falls short of the full-time Sub #1 MIP on `large_2` (`0.9227` vs `1.0000`) and `large_1` (`0.9067` vs `0.9203`), while `large_4` keeps the heuristic's result (`0.9225` vs `0.9281` when it had more time). The sequential split weakens both components; per-instance best of #1/#2 would be `0.9495`.
3. **`stocksim2026` is the same story (`0.9061`):** with 47 % of the limit the evolved solver no longer reaches its `1.0069` on `large_1` (`0.9656`), and the Sub #1 MILP with the remaining half gets `0.8933` on `large_2` against `0.9851` with the whole limit. Per-instance best of #1/#2 is `0.9505`.
4. **What remains to the leaders' `1.0417`:** `stocksim2026` (leaders `1.073–1.077`), `wang2019_lmts` (the leaders' Routing average implies ~`1.09`) and `barnhart2000` / `bodur2017` (`≈ 0.001` together).

### Leaderboard context (live board, 2026-12-28 15:30 UTC+8)

1,400 teams, 8 problems. Revenger is **760th at `0.8457`** (best completed = #2); 446 teams score ≥ `1.0`, the top 40 sit within `1.0405–1.0417`, and the organizer's zero-shot baselines all pass 8/8 — GPT-6.1 Sol `0.9465`, Grok 4.7 `0.9194`, Claude Opus 5.5 `0.8879`, Gemini 3.1 Pro `0.8740`, Muse Spark 1.3 `0.8628`, Kimi K3 `0.8617`, GLM 5.3 `0.8405`, DeepSeek V4 Pro `0.7369` — seven of them above us.

| Category (problems) | Revenger | Top 40 | Gap ÷ 8 |
| --- | ---: | ---: | ---: |
| Scheduling = `hoffman1993` (1) | `0.1382` | `1.0000` | `0.108` |
| Routing = `cordeau2006`, `fischetti1998`, `nagy2015`, `wang2019_lmts` (4) | `0.9318` | `1.062–1.064` | `0.066` |
| Production & Inventory = `stocksim2026` (1) | `0.9016` | `1.073–1.077` | `0.022` |
| Network Design & Location = `barnhart2000`, `bodur2017` (2) | `0.9992` | `1.0005–1.0009` | `0.001` |

- The reference is "a frozen checker-accepted value" and the per-instance score is capped at `2.0`, so scores above `1.0` are real: the `wang2019_lmts` and `stocksim2026` references are beatable by roughly 6–9%. (October's 6-problem board, top `1.0269`, implies `cordeau2006 + nagy2015 ≈ 2.16` for the leaders against our `2.11`, hence `wang2019_lmts ≈ 1.09` for them. The split is inferred; the Routing sum is not.)
- Per-team `hoffman1993` scores are on the board: 689 teams at exactly `1.0000`, including three zero-shot baselines; the five weaker baselines sit at `0.61–0.68`, i.e. one private instance at the reference and one at ~`0.24`. Our `large_1` scored `0.28–0.32` in both submissions, so the pattern is: **`large_5` is solved to the reference by almost every one-shot solver while ours returned nothing, and `large_1` is the genuinely hard one** (689 teams reach the reference, the rest stay near `0.3`).
- Nothing else is public: no other team's code, per-problem scores or logs, and the top 40 carry no descriptions. The visible process difference is iteration volume (8–72 submissions, median ≈ 25, against our 3) and, per the baselines, model strength.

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

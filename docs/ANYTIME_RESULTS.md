# ANYTIME_RESULTS — anytime & equal-repair tables (paper-facing)

Generated 2026-11-17 as a **derived-only** deliverable: no code was edited, no experiment was
re-run, and no number below is estimated. Every value was recomputed from the raw artifacts listed
in §0.2 (Python 3.12 venv, `numpy` only; reproduction snippet in Appendix A).

Scope: the DRL-hybrid ALNS ruin-recreate policy (`alns_ruin_policy_v2.pt`) versus a random-ruin
control under an **equal repair budget**, plus the wider equal-repair benchmark context.

---

## 0. Read this first — three pitfalls that change how the tables must be read

1. **Units.** All `δ` values in this document are **percent** (`(DRL − random) / random × 100`);
   **negative = DRL better**. `artifacts/rl/anytime_summary.json` stores the same quantity as a
   **fraction**: its `mean_rel_diff = 2.2521` means **+225.21 %**, not 2.25 %. Verified to 1e-15
   (`mean_rel_diff = mean(δ) / 100` in all three checkpoints).
2. **Seed-set composition, not method quality, drives the per-case means.** On `12×4` the full-set
   mean ordering is `ALNS(1540) < random(8731) < DRL(10461)`, yet on the five instances that all
   three methods actually share, the ordering **inverts**: `DRL(1265) < random(1626) < ALNS(2096)`
   (Table 6). The full-set means differ because the anytime arm is additionally measured on seeds
   11/12 (hard: 15415 / 51491) while ALNS is additionally measured on seeds 19/20 (easy: 144 / 156).
   **Never rank methods by per-case means over different seed sets.**
3. **Budget.** Only DRL-hybrid and random share a repair budget, and they do so in two matched
   pairs (the greedy arm and the sampled arm), each at 8 repairs. ALNS here is a 3-repair run, and
   Graph PPO / DQN are **constructive** policies with no repair budget at all. "Equal-repair" is
   therefore well defined only inside each pair; Table 4 marks every row accordingly.

### 0.1 Protocol (what "one repair" means)

* One **repair** = one `ruin_and_recreate` call: 2 coils are removed from the priority sequence and
  re-inserted one at a time, trying every position, keeping the best feasible rebuild.
* **DRL arm** (`eval_rl_alns_anytime.py`): 4 iterations × **2 repairs** = 8 repairs
  (1 repair using the policy's top-2 destroy choice, 1 repair using a random destroy choice; the
  better of the two is kept). The best-so-far is recorded once per iteration, hence **5 curve
  points** = repairs {0, 2, 4, 6, 8}.
* **Random arm**: 8 iterations × 1 repair = 8 repairs, **9 curve points**, averaged over **5
  restarts** (`random.Random(1000..1004)`; the RNG streams are fixed per instance, and the 5-restart
  mean is also what appears as `random_objective_mean` in the hybrid run).
* Checkpoint mapping used throughout: repair *k* → `drl_curve[k // 2]` and
  `random_curve_mean[k]`, with *k* ∈ {0, 2, 4, 6, 8}. Both arms start from the identical initial
  solution (verified: `drl_curve[0] == random_curve_mean[0]` in all 19 valid rows).
* Structural caveat: because the DRL arm keeps `min(policy, random)` every iteration,
  `E[DRL] ≤ E[random]` **by construction**, regardless of what the policy has learned. Any early
  advantage in the curves is partly a best-of-2 selection dividend, not policy skill. The 8-repair
  DRL arm also contains 4 purely random repairs, so this is "policy-or-random, keep better" vs
  "random", not a policy-vs-random ablation.

### 0.2 Sources (all recomputed; checksums prefix of sha256)

| File | Rows | Role here | sha256 (16) |
|---|---:|---|---|
| `artifacts/rl/alns_anytime.json` | 14 runs (6×2, 12×4 × 7 seeds) | Table 1 | `768a420b4f8f8ce8` |
| `artifacts/rl/alns_anytime_16x4.json` | 8 runs (5 valid) | Table 1 | `01af39869fa9059a` |
| `artifacts/rl/anytime_summary.json` | pooled summary | **cross-check only** | `ee237f3b7ff6f588` |
| `artifacts/rl/alns_ruin_hybrid_eval.metrics.json` | 18 runs (17 valid) | Tables 4, 5 (sampled arm) | `5fe2eaa7199a3583` |
| `artifacts/rl/alns_16x4_9seeds.json` | 27 runs (23 valid) | Tables 4, 5 (ALNS column) | `5669b0d2fb079f72` |
| `artifacts/rl/evaluation_graph_anchor_16x4_9seeds.json` | 9 runs | Table 4 (Graph PPO) | `a520bc5af8df2d5d` |
| `artifacts/rl/evaluation_dqn.json` | 3 runs (seed 9) | Table 4 (DQN) | `000c513a70e8cf2e` |
| `artifacts/rl/ablation_table.json` | 6 variants × 3 cases, seed 9 | **not used as evidence** (§0.2) | `8fbff6774f75464e` |
| `scripts/eval_rl_alns_anytime.py` | 115 lines | protocol reference | `a0cd7bb3072e92ea` |

Two artifact-hygiene findings, stated because they affect how these files may be cited:

* **`alns_ruin_hybrid_eval.json` is not JSON.** It is a `torch.save` checkpoint (zip archive,
  `state_dict` + `feat`). The evaluation rows live in `alns_ruin_hybrid_eval.metrics.json`. Do not
  ship the former as a results file.
* **`anytime_summary.json` has no generator in the repository** (`grep -rn anytime_summary` over
  `*.py` returns nothing). Its point estimates reconcile bit-exactly with Table 2, but its `ci95`
  field is in fraction units, uses an undocumented RNG/seed, and is **not bit-reproducible**; the
  intervals reported below are recomputed from scratch (percentile bootstrap, B = 10 000,
  seed = 12345, one reseed per checkpoint) and supersede it.

`ablation_table.json` is in the brief's read list but cannot support a benchmark claim: it is
seed-9-only (n = 1 per variant × case), and two of its row pairs are numerically identical
(`graph_anchor` = `no_mask` = 7416.00; `no_anchor` = `bc_graph` = 7978.67), so the "ablation" has
more variants than distinguishable outcomes. It is used for no table here.

---

## 1. Table 1 — Per-case / per-seed anytime values at 2 / 4 / 8 repairs

Objective is the unified scalar objective (lower is better); `init` is the shared starting solution
(due-ordered priority sequence + best-insertion repair). `rnd` is the mean of 5 random restarts.
`eff. fleet` is the fleet actually in force after `max_feasible_fleet` / `with_active_fleet`
(recomputed per instance, §5). `δ% = (DRL − rnd) / rnd × 100`, negative = DRL better.
Rows marked `—` are invalid starts (§5).

**Table 1.** Anytime objective values of the DRL-hybrid arm (greedy top-2 destroy) and the random-ruin
control at equal repair budget (2, 4, 8 repairs), per case and seed. `†` marks the single instance
that dominates the 2-repair mean (§6.1).

| case | seed | eff. fleet | init | DRL@2 | rnd@2 | δ2% | DRL@4 | rnd@4 | δ4% | DRL@8 | rnd@8 | δ8% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6×2 | 10 | 2 | 2977 | 2248 | 2392.8 | -6.05 | 2247 | 2054.2 | 9.39 | 1765 | 1861.4 | -5.18 |
| 6×2 | 11 | 2 | 92 | 82 | 80.0 | 2.50 | 82 | 79.0 | 3.80 | 82 | 78.0 | 5.13 |
| 6×2 | 12 | 2 | 81 | 80 | 74.6 | 7.24 | 80 | 73.2 | 9.29 | 74 | 73.0 | 1.37 |
| 6×2 | 13 | 2 | 4687 | 3468 | 76.6 | 4427.42 † | 76 | 76.0 | 0.00 | 76 | 76.0 | 0.00 |
| 6×2 | 15 | 2 | 89 | 68 | 68.8 | -1.16 | 68 | 68.0 | 0.00 | 68 | 68.0 | 0.00 |
| 6×2 | 17 | 2 | 87 | 85 | 85.4 | -0.47 | 85 | 85.0 | 0.00 | 85 | 85.0 | 0.00 |
| 6×2 | 18 | 2 | 69 | 66 | 67.2 | -1.79 | 66 | 66.0 | 0.00 | 66 | 66.0 | 0.00 |
| 12×4 | 10 | 4 | 4746 | 145 | 1897.0 | -92.36 | 145 | 730.2 | -80.14 | 141 | 286.0 | -50.70 |
| 12×4 | 11 | 3 | 24877 | 19771 | 17358.2 | 13.90 | 17843 | 14442.8 | 23.54 | 15415 | 12467.2 | 23.64 |
| 12×4 | 12 | 2 | 67260 | 55141 | 47541.4 | 15.99 | 51491 | 46961.6 | 9.64 | 51491 | 40515.2 | 27.09 |
| 12×4 | 13 | 4 | 2821 | 2579 | 2771.4 | -6.94 | 2574 | 2674.0 | -3.74 | 2574 | 2623.2 | -1.88 |
| 12×4 | 15 | 3 | 5016 | 3562 | 3887.4 | -8.37 | 3298 | 3885.6 | -15.12 | 3298 | 3788.8 | -12.95 |
| 12×4 | 17 | 3 | 170 | 150 | 159.4 | -5.90 | 150 | 154.6 | -2.98 | 150 | 152.6 | -1.70 |
| 12×4 | 18 | 4 | 1384 | 904 | 1284.8 | -29.64 | 897 | 1283.4 | -30.11 | 160 | 1281.4 | -87.51 |
| 16×4 | 9 | 4 | 223 | 222 | 222.6 | -0.27 | 222 | 217.8 | 1.93 | 222 | 211.6 | 4.91 |
| 16×4 | 10 | 4 | 2626 | 1435 | 1948.6 | -26.36 | 1435 | 1802.0 | -20.37 | 1425 | 1801.0 | -20.88 |
| 16×4 | 11 | 3 | — | — | — | — | — | — | — | — | — | — |
| 16×4 | 12 | 2 | — | — | — | — | — | — | — | — | — | — |
| 16×4 | 13 | 4 | 5788 | 5074 | 4780.0 | 6.15 | 4834 | 4681.4 | 3.26 | 4834 | 4394.0 | 10.01 |
| 16×4 | 15 | 3 | — | — | — | — | — | — | — | — | — | — |
| 16×4 | 17 | 3 | 33366 | 25880 | 28302.2 | -8.56 | 24175 | 27721.8 | -12.79 | 24175 | 26563.6 | -8.99 |
| 16×4 | 18 | 4 | 229 | 206 | 219.8 | -6.28 | 201 | 213.4 | -5.81 | 201 | 210.8 | -4.65 |

The same data in machine-readable form, plus the repair-6 checkpoint used in §7 and the wall-clock
columns: `artifacts/rl/anytime_table.csv` (schema in Appendix B).

---

## 2. Table 2 — Pooled wins / ties / losses and relative difference (19 valid rows)

**Table 2.** Paired comparison of the anytime DRL-hybrid arm (greedy top-2) against random-ruin over
19 valid case/seed rows at equal 8-repair budget. `δ` in percent, negative = DRL better. Ties are exact objective equality and are excluded
from the sign test. Intervals are percentile bootstrap (B = 10 000, seed = 12345) of the mean and of
the median.

| repairs | n | W / T / L | mean δ% | median δ% | 1–1 trimmed mean δ% | 95 % CI mean | 95 % CI median | sign test p (2-sided) | p (1-sided) | win rate [CP 95 %] |
|---:|---:|---|---:|---:|---:|---|---|---:|---:|---|
| 2 | 19 | **13 / 0 / 6** | **+225.21** | **−1.79** | −3.29 | [−16.63, +697.60] | [−6.94, +2.50] | 0.167 | 0.084 | 68.4 % [43.5, 87.4] |
| 4 | 19 | 8 / 4 / 7 | −5.80 | 0.00 | −3.15 | [−16.50, +2.31] | [−5.81, +3.26] | 1.000 | 0.500 | 53.3 % [26.6, 78.7] |
| 6 \* | 19 | 9 / 4 / 6 | −7.94 | 0.00 | −5.32 | [−19.55, +1.49] | [−9.85, +1.37] | 0.607 | 0.304 | 60.0 % [32.3, 83.7] |
| 8 | 19 | **9 / 4 / 6** | **−6.44** | **0.00** | −3.64 | [−18.31, +3.36] | [−5.18, +1.37] | 0.607 | 0.304 | 60.0 % [32.3, 83.7] |

\* repair = 6 is a post-hoc supporting checkpoint (the data is in the curves; it is not one of the
preregistered 2/4/8 points). Its W/T/L and sign test coincide with repair 8 because the two arms'
orderings do not change between 6 and 8 repairs.

Reading notes:

* **No checkpoint is significant.** All two-sided sign-test p ≥ 0.167 and every interval contains 0.
* **The 2-repair mean is unusable.** It is one instance (`6×2/13`, δ = +4427 %): leave it out and the
  same checkpoint reads **−8.24 %**. Leave-in/leave-out flips the sign, so the mean carries no
  information here; the reportable statistic is the median (−1.79 %) or the trimmed mean (−3.29 %).
* **Ties are all one case.** The 4 ties at repairs 4 and 8 are `6×2` seeds 13/15/17/18, where both
  arms reach the identical optimum. `6×2` is saturated (final objectives 66–85 for six of its seven seeds) and has
  essentially no discriminating power; it should not be offered as "wins".

---

## 3. Table 3 — Stratified by case (descriptive; n is too small for intervals)

**Table 3.** Pooled comparison disaggregated by case. Case-level n = 5–7, so no intervals are
reported; these rows describe, they do not test.

| case | n | repairs | W / T / L | mean δ% | median δ% |
|---|---:|---:|---|---:|---:|
| 6×2 | 7 | 2 | 4 / 0 / 3 | +632.53 | −0.47 |
| 6×2 | 7 | 4 | 0 / 4 / 3 | +3.21 | 0.00 |
| 6×2 | 7 | 8 | 1 / 4 / 2 | +0.19 | 0.00 |
| 12×4 | 7 | 2 | 5 / 0 / 2 | −16.19 | −6.94 |
| 12×4 | 7 | 4 | 5 / 0 / 2 | −14.13 | −3.74 |
| 12×4 | 7 | 8 | 5 / 0 / 2 | −14.86 | −1.88 |
| 16×4 | 5 | 2 | **4 / 0 / 1** | −7.06 | −6.28 |
| 16×4 | 5 | 4 | 3 / 0 / 2 | −6.76 | −5.81 |
| 16×4 | 5 | 8 | 3 / 0 / 2 | −3.92 | −4.65 |

The pooled 2-repair "13 wins" is a composition effect: `12×4` and `16×4` are consistently negative
(median −1.9 % … −6.9 % at all three checkpoints) while `6×2` is flat-to-positive and saturates. The
pooled sign is set by how much the `6×2/13` outlier weighs, not by a consistent case-level effect.

---

## 4. Table 4 — Equal-repair benchmark, five method families

Two blocks: (4.1) what is actually comparable, (4.2) descriptive objective levels.

### 4.1 Comparability matrix

| case | DRL-hybrid (8 repairs) | random (8 repairs) | ALNS (3 repairs) | Graph PPO (constructive) | DQN (constructive) |
|---|---|---|---|---|---|
| 6×2 | ✔ n = 9 (hybrid run) · ✔ n = 7 (anytime run) | ✔ paired with both | ✘ different budget | — not run | ✘ constructive, n = 1 |
| 12×4 | ✔ n = 8 · ✔ n = 7 | ✔ paired with both | ✘ different budget | — not run | ✘ constructive, n = 1 |
| 16×4 | — not run (hybrid) · ✔ n = 5 (anytime) | ✔ paired with anytime | ✘ different budget | ✘ constructive + **different instance** | ✘ constructive, n = 1 |

✔ = same instance set, same start, same repair budget ⇒ paired test possible.
✘ = do not place in the same comparison (reason given).
The two DRL arms are **different runs of the same policy**: the hybrid run samples destroy actions
(`multinomial`), the anytime run takes a greedy `top-2`. They must not be merged into one "DRL" row.

### 4.2 Objective levels (descriptive only — not a ranking; see pitfall 2)

**Table 4.** Best-available objective (lower is better) per method and case, each on its own seed set.
`n` and the seed sets are part of the result: means over different seed sets are not comparable
(Table 6 shows the inversion this produces). `—` = not run or not defined.

| case | method | budget | n | mean objective | median objective | comparable? |
|---|---|---|---:|---:|---:|---|
| 6×2 | DRL-hybrid (sampled) | 8 repairs | 9 | 1907.00 | 77 | ✔ vs random |
| 6×2 | random (mean of 5) | 8 repairs | 9 | 1875.07 | 78 | ✔ vs DRL |
| 6×2 | DRL-hybrid (greedy) | 8 repairs | 7 | 316.57 | 76 | ✔ vs random |
| 6×2 | random (mean of 5) | 8 repairs | 7 | 329.63 | 76 | ✔ vs DRL |
| 6×2 | ALNS | 3 repairs | 9 | 345.00 | 79 | ✘ budget |
| 6×2 | Graph PPO | constructive | — | — | — | — |
| 6×2 | DQN | constructive | 1 | 20643 (raw) / 18985 (guarded) | — | ✘ |
| 12×4 | DRL-hybrid (sampled) | 8 repairs | 8 | 9082.88 | 1372.5 | ✔ vs random |
| 12×4 | random (mean of 5) | 8 repairs | 8 | 7779.47 | 1952.3 | ✔ vs DRL |
| 12×4 | DRL-hybrid (greedy) | 8 repairs | 7 | 10461.29 | 2574 | ✔ vs random |
| 12×4 | random (mean of 5) | 8 repairs | 7 | 8730.63 | 2623.2 | ✔ vs DRL |
| 12×4 | ALNS | 3 repairs | 7 | 1540.14 | 1381 | ✘ budget |
| 12×4 | Graph PPO | constructive | — | — | — | — |
| 12×4 | DQN | constructive | 1 | 3039 (raw) / 3039 (guarded) | — | ✘ |
| 16×4 | DRL-hybrid (sampled) | 8 repairs | — | — | — | not run |
| 16×4 | DRL-hybrid (greedy) | 8 repairs | 5 | 6171.40 | 1425 | ✔ vs random |
| 16×4 | random (mean of 5) | 8 repairs | 5 | 6636.20 | 1801 | ✔ vs DRL |
| 16×4 | ALNS | 3 repairs | 7 | 11528.71 | 8463 | ✘ budget |
| 16×4 | Graph PPO | constructive | 9 | 18064.22 raw / 16852.33 guarded | — | ✘ |
| 16×4 | DQN | constructive | 1 | 4069 (raw) / 3845 (guarded) | — | ✘ |

Seed sets: DRL-hybrid/random (hybrid run) — 6×2 `9,10,11,12,13,14,15,17,18`, 12×4 same minus 14.
Anytime — 6×2 & 12×4 `10,11,12,13,15,17,18`; 16×4 `9,10,13,17,18`. ALNS — `10,11,13,14,15,17,18,19,20`
(valid: 6×2 all 9; 12×4 `10,13,15,17,18,19,20`; 16×4 `10,11,13,17,18,19,20`). Graph PPO — 16×4
`10,11,13,14,15,17,18,19,20`. DQN — seed 9 only.

Notes that the table cannot show:

* **Graph PPO is evaluated on a different instance for every reduced-fleet seed.**
  `evaluate_rl.py` does **not** apply `max_feasible_fleet` / `with_active_fleet`, whereas the
  repair-based pipelines do. Seeds whose fleet is reduced (`16×4` 11, 12, 15, 16, 17) are
  *4-vehicle* instances in the PPO rows and *2–3-vehicle* instances in the ALNS/anytime rows, so
  those objectives are not on the same problem. DQN ran only seed 9, where no reduction applies and
  the instances do match — its problem is the baseline, not the instance.
* **The baselines differ too.** On `16×4/9` the repair-based pipelines start from 223, while the
  constructive baseline in the PPO/DQN row scores 3845. PPO's "−7 % vs its own baseline" and the
  anytime arm's "−6 % vs random" are relative to radically different reference solutions and cannot
  be tabulated as if they were one scale.
* **ALNS is a 3-repair run** (`alns_16x4_9seeds.json`, `iterations=3`, `ruin=2`; one repair per
  iteration), i.e. 2.7× **fewer** repairs than the 8-repair DRL arms. It is not an equal-budget
  control. The only equal-budget ALNS artifact is `alns_baseline.json` (4 repairs, seed 9 only):
  `16×4/9` ALNS@4 = 223 vs DRL@4 = 222 vs random@4 = 217.8 — a single instance, anecdote only.

### 4.3 Paired summary — the two genuinely equal-repair comparisons

**Table 5.** Wins/ties/losses and relative difference for the only two matched protocols, by case.
Negative δ = DRL better. Both families use the same starts, the same 8-repair budget, and the same
5-restart random control.

| protocol | case | n | W / T / L | mean δ% | median δ% |
|---|---|---:|---|---:|---:|
| DRL-hybrid greedy (anytime) | 6×2 | 7 | 1 / 4 / 2 | +0.19 | 0.00 |
| DRL-hybrid greedy (anytime) | 12×4 | 7 | 5 / 0 / 2 | −14.86 | −1.88 |
| DRL-hybrid greedy (anytime) | 16×4 | 5 | 3 / 0 / 2 | −3.92 | −4.65 |
| DRL-hybrid greedy (anytime) | **all** | **19** | **9 / 4 / 6** | **−6.44** | **0.00** |
| DRL-hybrid sampled (hybrid eval) | 6×2 | 9 | 2 / 6 / 1 | +2.08 | 0.00 |
| DRL-hybrid sampled (hybrid eval) | 12×4 | 8 | 6 / 0 / 2 | −24.42 | −9.23 |
| DRL-hybrid sampled (hybrid eval) | **all** | **17** | **8 / 6 / 3** | **−10.39** | **0.00** |

Pooled hybrid-eval interval (recomputed, B = 10 000): mean δ% 95 % CI **[−26.57, +3.07]**, median
**[−5.64, 0.00]**, sign test **p = 0.227**. Same verdict as the anytime arm: direction favouring DRL
on the larger cases, not significant.

### 4.4 Same instances, different budgets (the composition check)

**Table 6.** Methods restricted to the seeds present in *all three* repair-based runs, per case — the
only table here where those methods meet on the same instances. Budgets still differ (8 vs 3
repairs), so it is descriptive, not a ranking.

| case | common seeds | n | DRL-hybrid@8 mean / median | random@8 mean / median | ALNS@3 mean / median |
|---|---|---|---:|---:|---:|
| 6×2 | 10, 11, 13, 15, 17, 18 | 6 | 357.00 / 79 | 372.40 / 77 | 437.33 / 79 |
| 12×4 | 10, 13, 15, 17, 18 | 5 | **1264.60** / 160 | 1626.40 / 1281.4 | 2096.20 / 2821 |
| 16×4 | 10, 13, 17, 18 | 4 | **7658.75** / 3129.5 | 8242.35 / 3097.5 | 9719.50 / 3606.5 |

Compare with Table 4's full-set means: `12×4` reads ALNS 1540 vs DRL 10461 (full sets) but
DRL 1265 vs ALNS 2096 (common instances). The full-set figure is driven by *which* seeds each method
additionally covers, so a paper statement such as "ALNS is 6.8× better on 12×4" would not survive a
paired reading. Report Table 6, not Table 4, if a cross-method number is needed.

---

## 5. Invalid seeds, coverage, and what "invalid" means

**Invalid = the shared starting solution is infeasible**, not a run that crashed and not a result that
was discarded after the fact. `initial(inst)` in `eval_rl_alns_anytime.py` returns `None` when the
due-ordered priority sequence cannot be replayed on the reduced fleet; both arms are then dropped
together before any repair happens. This makes the exclusion symmetric across arms (no differential
attrition), but it is deterministic and **selection-dependent**.

Re-instantiated all 22 case/seeds read-only and reproduced the artifact exactly: the 19 inits recorded
in Table 1 match the recomputed start objectives to the unit, and the invalid set is exactly
`16×4 ∈ {11, 12, 15}`.

**Table 7.** Seeds that are invalid in at least one artifact, with the fleet actually in force. The
"start feasible" column refers to the due-sorted best-insertion start used by the anytime / hybrid
protocol.

| case | seed | nominal → effective fleet | due-sorted start feasible | anytime | hybrid eval | ALNS@3 |
|---|---:|---|---|---|---|---|
| 16×4 | 11 | 4 → 3 | **no** | invalid | not run | valid (17640) |
| 16×4 | 12 | 4 → 2 | **no** | invalid | not run | invalid |
| 16×4 | 15 | 4 → 3 | **no** | invalid | not run | invalid |
| 16×4 | 14 | 4 → 4 | **no** | not run | not run | invalid |
| 12×4 | 14 | 4 → 4 | **no** | not run | invalid | invalid |
| 12×4 | 11 | 4 → 3 | yes (24877) | valid | valid | invalid |
| 12×4 | 12 | 4 → 2 | yes (67260) | valid | valid | invalid |
| 6×2 | all run seeds | 2 → 2 | yes | valid | valid | valid |

Consequences that must be stated in the paper:

1. **Invalidity is start-rule-specific, not instance-specific.** ALNS's fallback start
   (`priority_release` / `priority_product` / swap / rotate) makes `16×4/11` valid (objective 17640),
   while `12×4/11` and `12×4/12` are valid for the due-sorted start and invalid for ALNS. Therefore
   every method's `16×4` column is computed on a *different instance subset*, and no cross-method
   `16×4` mean is a clean comparison.
2. **The 16×4 valid subset under-represents tight fleets.** Exclusions are 3/8 = 37.5 % on `16×4`
   (0/14 on 6×2 and 12×4). All three excluded seeds are fleet-constrained (4→3, 4→2, 4→3); four of
   the five valid seeds are 4→4. Any `16×4` claim is a claim about *fleet-unconstrained 16×4
   instances*, not about `16×4`.
3. **Coverage versus the official holdout.** The official 16×4 holdout is
   `10, 11, 13, 14, 15, 17, 18, 19, 20`. The anytime run covers 6 of those seeds and 4 valid ones
   (`10, 13, 17, 18`), and adds off-protocol seeds `9` (16×4) and `12` (6×2, 12×4). Of the 19 valid
   rows, **16 are on the official holdout and 3 are not**. The anytime protocol is therefore not the
   9-seed protocol used by the PPO/ALNS headline numbers and cannot be reported as "on the holdout".
4. Seeds `14` and `16` were never run for 6×2/12×4; `16×4` never ran `14, 16, 19, 20`. The seed list is
   documented in `README.md:92-93` (not cherry-picked after the fact), but the `protocol.py`
   seed-locking required by the roadmap does not exist in the repository.

---

## 6. Non-significance — the exact statements

### 6.1 Why the 2-repair result must not be reported as a win

* 13/19 wins, but two-sided exact sign test **p = 0.167** (one-sided 0.084). The win rate 68.4 % has a
  95 % Clopper–Pearson interval of **[43.5 %, 87.4 %]**, which comfortably includes 50 %.
* The mean (+225.21 %) and the win count point in **opposite** directions: one row (`6×2/13`,
  +4427 %) dominates the mean while the other 18 rows span −92.36 % to +27.09 %. Dropping that row
  gives −8.24 %; the trimmed mean is −3.29 %. A statistic whose sign depends on one of nineteen rows
  is not a result.
* The 2-repair DRL advantage has a mechanical component: the DRL arm performs `min(policy, random)`
  each iteration, so its 2-repair value is a best-of-2 and is stochastically ≤ the pure-random value
  **even for a useless policy**. The 13 wins are consistent with selection alone.

### 6.2 Structural limits of this evidence

* **19 rows are not 19 repetitions.** Each row is a different instance (final objectives span
  66–51491). The relative difference removes scale but not the near-3-order-of-magnitude weight
  imbalance; a 27 % gap on a 51491 instance and a 5 % gap on a 92 instance enter any mean equally.
* **The noise is asymmetric between arms.** Each instance has exactly **one** DRL trajectory (single
  `random.Random(seed)`) but **five** random restarts, whose mean is used. Bootstrap over rows treats
  them as exchangeable and therefore understates uncertainty; the between-run variance of the DRL arm
  is not measurable from these artifacts at all.
* **The random control is the mean-of-5, not the best-of-5.** Against the stronger, more realistic
  best-of-5 control, the hybrid-eval DRL arm wins only **2 of 17** rows (mean δ **+6.64 %**, median
  0.00 %) — i.e. it loses to the best of the same five restarts it is compared against. If a paper
  claims "better than the random baseline", it must specify which baseline; the mean-of-5 claim does
  not survive the best-of-5 control.
* **Wall clock is not an efficiency result.** At 8 repairs: DRL mean **0.3882 s** vs random
  **0.4062 s** (ratio 0.956; per case 6×2 1.06, 12×4 0.87, 16×4 1.01; per-row range 0.745–1.341,
  median 0.986). This is "same repair count takes about the same time", not time-to-target, and the
  random arm's 5 restarts are not charged to its budget.

---

## 7. Derived supporting statistic: earlier saturation (optional, post-hoc)

Defined per row as `share_k = (init − obj_k) / (init − obj_final) × 100` for each arm, i.e. how much of
that arm's **own** total improvement is already captured at *k* repairs. This is independent of which
arm ends up better, and is the only statistic in this dataset that reaches conventional significance.
It is **post-hoc and derived**, and it is partly a consequence of the best-of-2 rule (§0.1) — it
supports "saturates earlier", never "is better".

**Table 8.** Self-improvement share by checkpoint, both arms.

| repairs | DRL share mean / median | DRL rows ≥ 99 % of own final | random share mean / median | random rows ≥ 99 % | paired diff (DRL − random) W/T/L | median diff | sign test p |
|---:|---|---:|---|---:|---|---:|---:|
| 2 | 78.48 % / 84.63 % | 8 / 19 | 68.95 % / 73.73 % | 1 / 19 | 14 / 0 / 5 | +7.78 pp | 0.064 |
| 4 | 88.83 % / 100.00 % | 15 / 19 | 87.88 % / 90.04 % | 5 / 19 | 10 / 4 / 5 | +7.14 pp | 0.302 |
| 6 | **100.00 % / 100.00 %** | **19 / 19** | 96.08 % / 99.96 % | 11 / 19 | 10 / 9 / 0 | +0.04 pp | **0.002** |

The cleanest phrasing this supports: *"at 6 repairs, all 19 DRL trajectories have reached their own
final objective, versus 11 of 19 random trajectories"* — with the confound stated. Note the reverse
side: some DRL rows saturate early **because they stall** (`6×2/13` reaches only 26 % of its own
improvement at 2 repairs; random is at 100 %). Early saturation is not automatically good.

---

## 8. What this evidence may and may not support

**May be stated (each number above is reproducible from the listed artifacts):**

1. At equal 8-repair budget over 19 rows, the median relative difference is **0.00 %** and the paired
   record is **9 / 4 / 6** (sign test p = 0.607): **no detectable quality difference**.
2. At 2 repairs the paired record is **13 / 0 / 6** (win rate 68.4 %, 95 % CI 43.5–87.4 %) with
   median **−1.79 %**; this is a **directional, non-significant** observation (p = 0.167), whose mean
   is not reportable (+225 % is one row).
3. `12×4` and `16×4` medians favour DRL at all three checkpoints (−1.9 % … −6.9 %); `6×2` is saturated
   and flat from 4 repairs (4 exact ties).
4. DRL trajectories reach their own final objective earlier: **19/19 at 6 repairs vs 11/19** for
   random; at 2 repairs the gap is 78.5 % vs 69.0 % of own improvement (p = 0.064).
5. Wall-clock at equal repair count is approximately equal (0.388 s vs 0.406 s).

**May not be stated:**

1. ❌ "Significantly faster / significantly better / anytime win". Every p ≥ 0.167, every CI spans 0.
2. ❌ Attributing the anytime advantage to the learned policy. The arm is best-of-2 and half of its
   8 repairs are random; the ablations needed to separate the two (policy-only arm, random best-of-2
   arm) do not exist in the repository.
3. ❌ Extrapolating to the official 9-seed holdout, or calling these results "on the holdout".
4. ❌ Extrapolating to all of `16×4`: 3/8 seeds are excluded and they are exactly the tight-fleet ones.
5. ❌ Ranking methods by Table 4's per-case means. On common instances the ordering inverts (§4.4).
6. ❌ Any "solves faster / more efficient" claim: the timing is equal-repair wall clock, not
   time-to-target, and the random control's 5 restarts are not costed.
7. ❌ Any statement about DRL run-to-run variance: one trajectory per instance.
8. ❌ Using `6×2` as evidence of superiority at all: saturated, 4 exact ties, final objectives 66–85 on six of seven seeds.

---

## Appendix A — reproduction

```bash
cd /Users/naor/PycharmProjects/steel-coil-scheduling
.venv/bin/python - <<'EOF'
import json, numpy as np
art = 'artifacts/rl/'
rows = json.load(open(art+'alns_anytime.json'))['rows'] + \
       json.load(open(art+'alns_anytime_16x4.json'))['rows']
v = [r for r in rows if r.get('valid')]
rel = lambda r, k: (r['drl_curve'][k//2] - r['random_curve_mean'][k]) / r['random_curve_mean'][k] * 100
for k in (2, 4, 6, 8):
    d = np.array([rel(r, k) for r in v])
    w, t, l = (d < 0).sum(), (d == 0).sum(), (d > 0).sum()
    rng = np.random.default_rng(12345)                 # reseeded per checkpoint
    idx = rng.integers(0, len(d), (10000, len(d)))
    print(k, f"n={len(d)} W/T/L={w}/{t}/{l} mean={d.mean():.4f}% median={np.median(d):.4f}% "
          f"CImean={np.percentile(d[idx].mean(1), [2.5, 97.5]).round(2)}")
EOF
```

Expected output: `2 … 13/0/6 mean=225.2133% median=-1.7857%`, `4 … 8/4/7 mean=-5.8006% median=0.0000%`,
`6 … 9/4/6 mean=-7.9378%`, `8 … 9/4/6 mean=-6.4359%`. Sign tests are exact binomial on W/L with ties
excluded (repairs 4 and 8: n_eff = 15). Clopper–Pearson intervals are exact binomial inversion.

Effective fleet / start feasibility is reproduced by instantiating each case/seed and applying
`max_feasible_fleet` + `with_active_fleet` before evaluating the due-sorted start — the same sequence
as `eval_rl_alns_anytime.py:86-100`.

## Appendix B — `artifacts/rl/anytime_table.csv` schema

One row per case/seed (22 rows = 19 valid + 3 invalid; invalid rows have `valid=false` and empty
metrics). 23 columns:

| column | meaning |
|---|---|
| `case`, `seed` | instance identifier |
| `effective_fleet` | vehicles actually in force after fleet reduction |
| `valid` | `true`/`false`; `false` = infeasible shared start, no data |
| `init` | shared starting objective |
| `drl_{2,4,6,8}`, `random_{2,4,6,8}` | best-so-far objective at that repair count (random = mean of 5 restarts) |
| `rel_{2,4,6,8}_pct` | `(drl − random) / random × 100`; **negative = DRL better** |
| `outcome_{2,4,6,8}` | `win` / `tie` / `loss` from DRL's perspective |
| `drl_seconds`, `random_seconds_mean` | wall clock for 8 repairs (single run; random = mean of 5) |

Repair 6 is included for traceability of §7; the paper tables use 2/4/8 only.
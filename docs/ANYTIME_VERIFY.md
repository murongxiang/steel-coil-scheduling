# ANYTIME_VERIFY — independent verification of the anytime artifacts

Date: 2026-11-17. Verifier role: independent agent. Scope: re-derive every reported
win/loss count and every quoted significance number from the raw artifacts, test the
equal-repair claim, test the "no Graph start" claim, and test that invalid seeds are
not silently dropped.

Method: **read-only recomputation**. No code was edited, no experiment was re-run, and
no existing artifact was modified. Every number below was recomputed from the JSON in
§0 in Python 3.12.14 (project venv: numpy 2.0.2, torch 2.9.1), using an independent
implementation of the sign test, the percentile bootstrap and the Clopper–Pearson
interval (scipy is not installed; the intervals were built from a hand-rolled
regularized incomplete beta and validated on the two textbook anchors 0/10 → [0, 30.8]
and 10/10 → [69.2, 100]). The only write is this file.

Two of the four targets named in the brief are **newer than every existing doc**
(`alns_anytime_expanded.json` 00:53, `alns_operator_anytime_metrics.json` 01:14; the
newest doc, `ANYTIME_RESULTS.md`, is 00:56 and never mentions either file). So for those
two artifacts the "claims" are their own `summary` / `verdict` blocks and the docstrings
of their generators; there is no prose claim anywhere in `docs/` that cites them (checked
with `grep -rn "expanded\|operator_anytime\|alns_anytime_expanded" --include=*.md`).

---

## 0. Files, sizes and checksums

`sha256` first 16 hex chars, computed with `shasum -a 256`.

| File | sha256 (16) | Rows |
|---|---|---:|
| `artifacts/rl/alns_anytime.json` | `768a420b4f8f8ce8` | 14 |
| `artifacts/rl/alns_anytime_16x4.json` | `01af39869fa9059a` | 8 |
| `artifacts/rl/anytime_summary.json` | `ee237f3b7ff6f588` | 19 |
| `artifacts/rl/anytime_table.csv` | — (23 lines = header + 22) | 22 |
| **`artifacts/rl/alns_anytime_expanded.json`** | **`6a849bff3f6c9891`** | 36 |
| **`artifacts/rl/alns_operator_anytime_metrics.json`** | **`4b3f6144dbea56c0`** | 19 |
| `artifacts/rl/alns_ruin_hybrid_eval.metrics.json` | `5fe2eaa7199a3583` | 18 |
| `artifacts/rl/alns_16x4_9seeds.json` | `5669b0d2fb079f72` | 27 |
| `artifacts/rl/evaluation_graph_anchor_16x4_9seeds.json` | `a520bc5af8df2d5d` | 9 |
| `artifacts/rl/evaluation_dqn.json` | `000c513a70e8cf2e` | 3 |
| `artifacts/rl/ablation_table.json` | `8fbff6774f75464e` | 6 |
| `scripts/eval_rl_alns_anytime.py` | `a0cd7bb3072e92ea` | 115 |
| `scripts/eval_rl_alns_anytime_expanded.py` | `3a731634731158c8` | — |
| `scripts/train_rl_alns_operator_anytime.py` | `03d4a8ccf806ffe7` | — |

All nine checksum prefixes published in `ANYTIME_RESULTS.md` §0.2 and
`ANYTIME_AUDIT.md` §0 reproduce **exactly**; none of the cited files has drifted since
the docs were written.

---

## 1. Commands run and outcomes

```bash
cd /Users/naor/PycharmProjects/steel-coil-scheduling

# (1) test suite
PYTHONPATH=src .venv/bin/python -m pytest -q
# -> .......................  [100%]
#    23 passed, 1 warning in 12.77s          (exit 0)

# (2) project verification entrypoint (the only one; no alternatives exist)
PYTHONPATH=src .venv/bin/python scripts/run_verification.py
# -> byte-identical re-derivation PASS, causal PASS, causal_u3 PASS, loading PASS,
#    negative_controls PASS, then ledger.audit():
#    {"all_pass": true, "exec_blockers": [], "violations": [],
#     "tally": {"VALID": 30, "REDUCED": 1}}
#    (exit 0)

# (3) checksums
shasum -a 256 artifacts/rl/*.json scripts/eval_rl_alns_anytime*.py \
    scripts/train_rl_alns_operator_anytime.py
```

Both gates **PASS**. The warning in (1) is the pre-existing
`enable_nested_tensor is True ...` torch notice from `tests/test_rl_graph.py`, not a
failure.

Independent recomputation used the snippets in Appendix A (all of them are pure
`json` + `numpy`/`math`; none imports project code except where a start is
re-instantiated).

---

## 2. Verdict at a glance

| # | Check | Verdict |
|---|---|---|
| 1 | Every reported win/tie/loss count matches the JSON | **PASS** — `ANYTIME_RESULTS` Tables 2/3/5/6/8, `ANYTIME_AUDIT` §1/§5, `anytime_summary.json`, expanded `summary`, operator `summary` all re-derived cell-by-cell |
| 2 | Equal-repair budgets are actually equal | **PASS** for both anytime artifacts (8 = 8 repairs, curve lengths 5 / 9, shared start). **FAIL** for `alns_operator_anytime_metrics.json`: its `compare()` applies an off-by-one index so 3-point arms are scored after **1** repair while 2-point arms are scored after **2**, and every "… vs random" comparison of a 2-point arm is 2 repairs against random's **1** |
| 3 | No Graph solution used as an anytime start | **PASS** — code path and per-row `start_source` both exclude Graph; only `priority_due` / `priority_release` / `priority_product` / `priority_swap` appear |
| 4 | Any claimed significance has a valid CI / p-value | **PASS** for `ANYTIME_AUDIT` / `ANYTIME_RESULTS` (all their significance statements are *negative*, and they reproduce). **FAIL** for six operator-metrics verdicts whose p/CI were computed on unequal budgets; only `op_oracle` survives a fair recomputation (and with a different p) |
| 5 | Invalid seeds are not silently dropped | **PASS** — old artifacts carry 3 `valid:false` rows, expanded carries all 36 planned rows including the 1 invalid one with an explicit `status`, operator artifact has no invalid rows and discloses its feasible-start-only 16×4 subset |

The headline result of the whole exercise: **the two new artifacts do not overturn any
old conclusion, but they do overturn one old *stratified* conclusion (§4.4), and the
operator artifact's significant p-values do not survive an equal-budget recomputation
(§5).**

---

## 3. Old 19-row anytime artifacts — all numbers reproduce

Recomputation (Appendix A.1) of the 19 valid rows in
`alns_anytime.json + alns_anytime_16x4.json`:

| repairs | n | W/T/L | mean δ% | median δ% | 1–1 trim δ% | mean 95% CI | median 95% CI | sign p (2-sided) | p (1-sided) | win rate [CP 95%] |
|---:|---:|---|---:|---:|---:|---|---|---:|---:|---|
| 2 | 19 | 13/0/6 | +225.2133 | −1.7857 | −3.2945 | [−16.63, +697.60] | [−6.94, +2.50] | 0.1671 | 0.0835 | 68.4 % [43.45, 87.42] |
| 4 | 19 | 8/4/7 | −5.8006 | 0.0000 | −3.1536 | [−16.50, +2.31] | [−5.81, +3.26] | 1.0000 | 0.5000 | 53.3 % [26.59, 78.73] |
| 6 | 19 | 9/4/6 | −7.9378 | 0.0000 | −5.3162 | [−19.55, +1.49] | [−9.85, +1.37] | 0.6072 | 0.3036 | 60.0 % [32.29, 83.66] |
| 8 | 19 | 9/4/6 | −6.4359 | 0.0000 | −3.6387 | [−18.31, +3.36] | [−5.18, +1.37] | 0.6072 | 0.3036 | 60.0 % [32.29, 83.66] |

Every figure in `ANYTIME_RESULTS.md` Table 2 (`13/0/6`, `8/4/7`, `9/4/6`, `−7.94`,
`−6.44`, `−3.29`, `−5.32`, `−3.64`, all CIs, p = 0.167 / 1.000 / 0.607 / 0.607) and in
`ANYTIME_AUDIT.md` §1 reproduces to the last printed digit. `68.4 % [43.5, 87.4]`
rounds correctly (exact lower bound 43.450 %).

Other verified items:

* **Per-case Table 3** (9 cells) reproduces exactly: `6×2` 4/0/3, 0/4/3, 1/4/2;
  `12×4` 5/0/2 ×3; `16×4` 4/0/1, 3/0/2, 3/0/2, with the published means/medians.
* **Table 8 (self-improvement share)** reproduces exactly: DRL 78.48 %/84.63 % at 2
  repairs (8/19 rows at ≥ 99 % of own final) vs random 68.95 %/73.73 % (1/19); paired
  diff 14/0/5, median +7.78 pp, p = 0.0636; at 4 repairs 88.83/100.00 vs 87.88/90.04,
  15/19 vs 5/19, 10/4/5, +7.14 pp, p = 0.3018; at 6 repairs **100.00/100.00 vs
  96.08/99.96, 19/19 vs 11/19, 10/9/0, +0.04 pp, p = 0.0020**.
* **Table 5 (hybrid eval)** reproduces exactly: 17 valid rows, 8/6/3, mean −10.3903 %,
  median 0.00 %, mean CI [−26.57, +3.07], median CI [−5.64, 0.00], p = 0.2266
  (doc: 0.227). The **best-of-5** control also reproduces: 2/9/6, mean **+6.6432 %**
  (doc: "wins only 2 of 17, mean +6.64 %").
* **Table 4 / Table 6** objective levels reproduce exactly (e.g. ALNS 6×2 345.00/79
  n=9, 12×4 1540.14/1381 n=7, 16×4 11528.71/8463 n=7; Graph PPO 18064.22 raw /
  16852.33 guarded n=9; DQN 20643/18985, 3039/3039, 4069/3845; Table 6 common-seed
  means 357.00/372.40/437.33, 1264.60/1626.40/2096.20, 7658.75/8242.35/9719.50).
* **Wall clock** reproduces: DRL 0.3882 s vs random 0.4062 s, ratio 0.956, per-row
  range 0.745–1.341, median 0.986, medians 0.3654 vs 0.3809.
* **`anytime_summary.json`** reconciles bit-exactly:
  `mean_rel_diff = mean(δ)/100` for all three checkpoints (max |diff| = 6.9e−18, i.e.
  the audit's "1e−15" claim holds), its `ci95 × 100 = [−16.80, +696.54]`, and its
  `time` block equals the recomputed means to 1e−16.
* **`anytime_table.csv`** was checked cell-by-cell (23 columns × 22 rows): 0 mismatches
  in `init`, `drl_k`, `random_k`, `rel_k_pct`, `outcome_k` and both timing columns.
* **Audit §3 leave-one-out / trimmed means** reproduce: k=2 full +225.21 % / median
  −1.79 % / trim −3.29 %, delete `6×2/13` → −8.24 %, LOO span −8.24 % … +242.86 %;
  k=4 trim −3.15 %, LOO −7.43 % (`12×4/11`) … −1.67 % (`12×4/10`); k=8 trim −3.64 %,
  LOO −8.30 % (`12×4/12`) … −1.93 % (`12×4/18`).

**Conclusion for check 1 (old artifacts): PASS.**

---

## 4. Expanded anytime artifact (36 rows) — counts pass, equal budget passes, plus one important new fact

### 4.1 Structure and bookkeeping

* 36 rows = 12 `6×2` (seeds 19–30) + 12 `12×4` (19–30) + 12 `16×4` (9–20); 36 unique
  `(case, seed)`; `complete: true`, `stopped_reason: "all rows completed"`.
* 35 valid + **1 invalid** (`16×4/12`), stored with `valid:false`,
  `status:"priority invalid after repair"`, `start_source:"unrepaired"` — **recorded,
  not dropped**.
* Valid rows: `drl_repairs = random_repairs = 8`; `drl_curve` length 5,
  `random_curve_mean` length 9; `drl_curve[0] == random_curve_mean[0]` (shared start)
  for all 35; both curves monotone non-increasing; `random_curve_mean` equals the
  element-wise mean of the 5 stored `random_curves` to 1e−9.
* 8 repairs per arm is real in code: `eval_rl_alns_anytime_expanded.py:106-152` —
  4 iterations × 2 `ruin_and_recreate` calls (policy top-2 ruin + one random ruin of 2,
  keep the better) versus 8 single-ruin repairs, 5 RNG streams `Random(1000+i)`.
  Ruin size is 2 coils in **both** arms, so per-repair work is identical.

**Equal-repair (check 2): PASS.** (The best-of-2 selection dividend inside the DRL arm
is a *disclosed* structural confound of the protocol, not an unequal budget; see
`ANYTIME_RESULTS` §0.1.)

### 4.2 Recomputed pooled summary — matches the artifact

| repairs | n | W/T/L | mean δ% | median δ% | sign p (2-sided, ties removed) |
|---:|---:|---|---:|---:|---:|
| 2 | 35 | 19/3/13 | +58.8946 | −0.2294 | 0.3771 |
| 4 | 35 | 17/8/10 | −1.0277 | 0.0000 | 0.2478 |
| 6 | 35 | 14/10/11 | −0.2218 | 0.0000 | 0.6900 |
| 8 | 35 | 10/11/14 | −0.9613 | 0.0000 | 0.5413 |

These are identical to `alns_anytime_expanded.json:summary.by_repair`, per case as well
(`6×2` 6/3/3, 4/8/0, 2/10/0, 1/11/0; `12×4` 6/0/6, 7/0/5, 7/0/5, 5/0/7; `16×4`
7/0/4, 6/0/5, 5/0/6, 4/0/7). **No significance is claimed anywhere in the artifact or
in any doc**, and none is available: all four sign tests are p ≥ 0.248.

Two cautions for anyone quoting this file:

* Its `mean_rel_pct` at 2 repairs (**+58.89 %**, i.e. DRL *worse*) is driven by a single
  row, `6×2/24` at **+2058.16 %**. Delete it and the mean is **+0.09 %**; the 1–1 trimmed
  mean is **+2.15 %**; the median is **−0.23 %**. A count of 19 wins out of 35 alongside
  a +58.9 % mean is the same sign-inversion pathology `ANYTIME_AUDIT` §3 documents for
  the old 2-repair row `6×2/13`. The expanded `summary` stores no trimmed mean and no
  CI, so the mean should not be quoted at all.
* The seed grids differ from the old run and from the official holdout: `6×2`/`12×4`
  use **19–30**, which is disjoint from the 9-seed holdout `10,11,13,14,15,17,18,19,20`.
  `16×4` uses 9–20, which **covers the entire official 16×4 holdout** — all nine
  holdout seeds (`10,11,13,14,15,17,18,19,20`) get a valid run; the only invalid row is
  seed `12`, which is outside the holdout. Net: the 35-row set is not the
  old 19-row set, and the pooled 35-row numbers must not be presented as "on the
  holdout" either.

### 4.3 The expanded artifact resolves the audit's open question — in the *unfavourable* direction

`ANYTIME_AUDIT` §4.3 said the direction of the valid-start selection bias "cannot be
determined from the existing artifacts". The expanded artifact answers it, because the
five old `16×4` valid rows reproduce **bit-identically** (checked: `5/5` rows have equal
`drl_curve` and equal `random_curve_mean`, so this is the same experiment plus six new
rows, not a re-run):

| `16×4` subset | n | repairs=2 | repairs=4 | repairs=6 | repairs=8 |
|---|---:|---|---|---|---|
| old valid five (9,10,13,17,18) | 5 | 4/0/1, −7.06 %, −6.28 % | 3/0/2, −6.76 %, −5.81 % | 3/0/2, −5.86 %, −5.28 % | 3/0/2, −3.92 %, −4.65 % |
| added six (11,14,15,16,19,20) | 6 | 3/0/3, −0.24 %, +0.13 % | 3/0/3, +0.96 %, +2.86 % | 2/0/4, **+9.31 %**, +6.88 % | 1/0/5, **+7.25 %**, +10.00 % |
| expanded eleven | 11 | 7/0/4, −3.34 %, −0.79 % | 6/0/5, −2.55 %, −5.81 % | 5/0/6, **+2.42 %**, +2.85 % | 4/0/7, **+2.17 %**, +4.91 % |

The four newly included tight-fleet instances (`11,14,15,16`: effective fleets 3,4,3,2
after fallback-repaired starts scoring 32147 / 42348 / 29764 / 104531) **reverse the sign
of the `16×4` result at 6 and 8 repairs**. So:

* `ANYTIME_RESULTS` §8 item 3 / Table 3 ("`12×4` and `16×4` medians favour DRL at all
  three checkpoints") remains **true for the old 19 rows only**;
* the audit's warning ("only claim *fleet-unconstrained* 16×4") was right and now has a
  measured direction: the excluded instances were **favourable to random**, not to DRL;
* no doc has yet claimed otherwise, so this is **not an overclaim** — but it must not be
  quietly dropped when the paper is written.

### 4.4 Invalid-seed handling (check 5)

The expanded run is a real improvement on the old one: three `16×4` seeds that the old
run silently lost (`11, 12, 15`) plus `14, 16` are now attempted, and `11/14/15/16` get
`priority_release` / `priority_product` / `priority_swap` starts from
`repair_priority` (`scripts/run_alns.py:48-80`). Only `16×4/12` remains infeasible and it
is written into the artifact with a status string. I re-instantiated all 24 case/seeds
read-only; the artifact's `start_source`, `active_fleet`, `init_objective` and the
invalid verdict reproduce exactly (e.g. `16×4/11 → priority_release, fleet 3, init
32147`; `16×4/12 → infeasible`).

---

## 5. `alns_operator_anytime_metrics.json` — **FAIL on equal budget and on its p-values**

This artifact *is* internally consistent: its `sign_test_p` and `boot_ci` implementations
are correct and I reproduced all 12 pooled arms bit-for-bit from its `rows` (n, W/T/L,
mean, median, trimmed mean, both CIs, p — all matched). The defect is upstream, in the
choice of checkpoint index.

### 5.1 The off-by-one that mixes repair budgets

`scripts/train_rl_alns_operator_anytime.py:377-411`:

```python
def compare(rows, arm, k, ref='random'):
    ...
    va, vb = a[k - 1], b[k - 1]
```

called with `k = K = 2` (`--repairs 2`, `protocol.repairs: 2`). But curve conventions
differ inside the same file:

* **3-point curves** `[init, after-1-repair, after-2-repairs]` —
  `anytime_greedy`, `anytime_sampled`, all `abl_*`, `long_operator`, **`random`**
  (`arm_operator`/`arm_fixed_op`/`arm_random` all append once per repair). Here
  `a[1]` is the value after **one** repair.
* **2-point curves** `[init, after-2-repairs]` —
  `anytime_hybrid`, `drl_hybrid`, `long_op_hybrid`, `random_best2`, and crucially
  `fixed_op`/`op_oracle` (`train_rl_alns_operator_anytime.py:607,612` store only
  `op_tab[op]`, the final of a 2-repair run). Here `a[1]` is the value after **two**
  repairs.

So for every 3-point arm the reported "2-repair" statistic is really the **1-repair**
statistic, and for every 2-point arm the comparison is **2 repairs against random's 1** —
precisely the `E[min(A,B)] ≤ E[B]` free dividend the docstring claims has been removed
("Evaluation is at *equal repair budget* -- exactly 2 `ruin_and_recreate` calls per arm",
`train_rl_alns_operator_anytime.py:38-40`). The protocol field `repairs: 2` and the
verdict's `fair_comparison_arms` are therefore both untrue as applied.

### 5.2 Recomputing at a genuinely equal 2-repair budget

`equal` = last point of every arm (after its 2 repairs) vs `random` at index 2 (its
after-2-repairs value). Same rows, same paired construction; only the index changes.

| arm | artifact claims (index 1) | equal 2-repair recompute |
|---|---|---|
| `fixed_op` (best fixed operator, "random") | 15/1/3, mean −13.64 %, med −2.44 %, p **0.0075**, CI [−26.74, −3.57] | **8/2/9**, mean −4.40 %, med 0.00 %, p **1.0000**, CI [−13.13, +2.21] |
| `op_oracle` (per-instance best of six) | 16/1/2, −18.43 %, −6.98 %, p **0.0013**, CI [−31.27, −8.13] | **14/2/3**, −9.65 %, −2.45 %, p **0.0127**, CI [−18.01, −2.94] |
| `random_best2` (selection dividend) | 14/0/5, −11.14 %, −3.80 %, p **0.0636** | **11/0/8**, −1.74 %, −0.24 %, p **0.6476** |
| `anytime_hybrid` (new policy + fallback) | 14/1/4, −12.08 %, −3.70 %, p **0.0309** | **12/1/6**, med −1.78 %, p **0.2379** |
| `drl_hybrid` (existing policy + fallback) | 13/1/5, −12.06 %, −5.58 %, p **0.0963** | **11/1/7**, med −0.18 %, p **0.4807** |
| `long_op_hybrid` | 15/1/3, −8.58 %, −1.83 %, p **0.0075** | **11/1/7**, mean +137.96 %, med −0.89 %, p **0.4807** |
| `anytime_greedy` (1 vs 1, so already equal — only mislabelled) | 10/0/9, −0.15 %, p 1.0000 | **9/4/6**, −2.56 %, med 0.00 %, p 0.6072 |
| `anytime_sampled` (1 vs 1) | 9/1/9, −1.41 %, p 1.0000 | **8/0/11**, mean +91.84 %, med +0.09 %, p 0.6476 |
| `long_operator` (1 vs 1) | 9/0/10, −2.37 %, p 1.0000 | **10/2/7**, mean +41.39 %, med −0.25 %, p 0.6291 |

(Equal-budget means are unstable — `6×2/13` alone contributes +1786 % to
`anytime_sampled` and +893 % to `long_operator` — so read W/T/L and medians, not means.
CIs for the equal-budget rows: `op_oracle` [−18.01, −2.94] mean, [−7.31, −0.18] median;
`fixed_op` [−13.13, +2.21]; `drl_hybrid` [−14.62, +282.52]; all computed with B=10 000,
seed 12345, percentile, one reseed per metric as the artifact documents.)

**Consequences.**

1. `best_fixed_operator_vs_random: p = 0.0075` is an artifact of doubling the budget;
   at equal budget it is exactly the null (8/2/9, p = 1.0) — as expected, because the
   "best fixed operator on train" *is* the random operator (`best_fixed_operator_on_train: "random"`), so that arm **is** the reference arm.
2. `oracle_operator_vs_random: p = 0.0013` is overstated by ~10×; at equal budget
   p = 0.0127 with a CI that still excludes zero. The *direction* survives, but this is
   a min-over-24-runs selection ceiling (6 operators × 4 streams), so it can support
   "operator headroom exists", **not** "an operator policy is better than random". The
   artifact itself labels it an "optimistic, selection-inflated bound" — that label is
   the only defensible reading of the number.
3. The `selection_dividend` (p = 0.0636) and the three hybrid-vs-random p-values
   (0.0309 / 0.0075 / 0.0963) are all budget artefacts. Against a genuinely equal
   2-repair random control, none is significant (p = 0.648 / 0.238 / 0.481 / 0.481).
   The hybrid-vs-hybrid contrasts (`new_policy_effect_vs_selection` =
   `anytime_hybrid` vs `random_best2`; `existing_drl_policy_effect_vs_selection` =
   `drl_hybrid` vs `random_best2`) compare two 2-point arms and **are** equal-budget;
   both are non-significant in the artifact itself (p = 1.0000).
4. The verdict's bottom line is **unchanged and correct**: `worth_keeping: false`,
   `beats_random_significant_p05: false`, `beats_selection_only: false`. But the last
   flag is computed as `anytime_greedy` (1 repair) vs `random_best2` (2 repairs,
   p = 0.0192 in the "significantly worse" direction); at equal budget it is 11/1/7,
   median −1.23 %, p = 0.4807 — still not better, so `false` stands for the right
   reason only by accident.

### 5.3 Two further accuracy problems in the same verdict block

* `fair_comparison_arms: "every stochastic arm is a mean over 5 streams; none is a
  single trace"` — **false for two arms**: `fixed_op` and `op_oracle` are built from the
  operator table, which uses `--op-streams 4` (`protocol.op_streams: 4`), and `op_oracle`
  is a minimum over 6 × 4 = 24 two-repair runs. They are not single traces, but they are
  not 5-stream means either, and they are the two arms whose p-values are the smallest.
* The "learned operator policy" is degenerate on this eval set:
  `learned_operator_usage = {random: 38, adjacent: 0, same_product: 0, same_order: 0,
  urgent: 0, high_mass: 0}` — 38 = 19 rows × 2 greedy repairs, i.e. it picks the
  **random** destroy operator at every step. Confirmed structurally: `abl_T4_rel`,
  `abl_T4_abs` and `anytime_greedy` are bit-identical on all 19 rows, and `abl_T2_abs`
  is bit-identical to `long_operator` on all 19 (policies collapsed to a single
  argmax operator each). Any sentence of the form "the new operator policy…" is
  therefore unsupported; the honest description is "a policy that collapsed to the
  random operator".

---

## 6. "No Graph solution was used as an anytime start" — PASS

* Old protocol: `scripts/eval_rl_alns_anytime.py:32-38` builds the start from due-date
  priority only (`initial()` → `evaluate(inst, order)`); there is no Graph import or
  Graph model load in the script. Invalid starts are written as `valid: false`.
* Expanded protocol: `scripts/eval_rl_alns_anytime_expanded.py:87-104` (`resolve_start`)
  only tries the due order, then `repair_priority` (static release/product/mass/
  processing orders, adjacent swaps, rotations) — the module docstring states
  "No Graph solution is ever used as a start".
  Every one of the 36 rows has `start_source ∈ {priority_due, priority_release,
  priority_product, priority_swap, unrepaired}`; the string `graph` does not appear in
  any `start_source` (checked programmatically).
* Operator artifact: `get_case` (`train_rl_alns_operator_anytime.py:114-137`) builds the
  due-sorted start itself and returns `None` when infeasible — no Graph, no fallback.
* Independent re-instantiation of all 24 relevant case/seeds reproduces each
  `start_source`, `active_fleet` and `init_objective` recorded in the expanded artifact
  (`16×4/11` 4→3 `priority_release` 32147; `14` 4→4 `priority_product` 42348; `15` 4→3
  `priority_release` 29764; `16` 4→2 `priority_swap` 104531; `12` infeasible).

---

## 7. Invalid seeds are not silently dropped — PASS (with two caveats)

| Artifact | Invalid rows recorded | Reason recorded | Caveat |
|---|---|---|---|
| `alns_anytime.json` / `alns_anytime_16x4.json` | 3: `16×4` 11, 12, 15 | only `valid:false`; the cause exists only in the docs | not dropped, but not self-describing |
| `alns_anytime_expanded.json` | 1: `16×4/12` | `status:"priority invalid after repair"`, `start_source:"unrepaired"` | full coverage of the 12-seed grid; none missing |
| `alns_operator_anytime_metrics.json` | 0 | n/a | 16×4 eval set is the feasible subset `9,10,13,17,18`; disclosed in `protocol.caveat` |

The old artifacts' three invalid rows are genuine start infeasibility, symmetric between
arms (both arms are dropped together, before any repair), and were reproduced
read-only: `16×4/11` → due start infeasible (fleet 3), `16×4/12` → infeasible (fleet 2),
`16×4/15` → infeasible (fleet 3), while `16×4/17` (fleet 3) is feasible. This matches
`ANYTIME_AUDIT` §4.1 and `ANYTIME_RESULTS` Table 7 exactly, including the audit's
"{4,3,2,4,3,3,4}" `12×4` fleet vector and "{4,4,4,3,4}" `16×4` vector, and ALNS's
`16×4/11 = 17640`.

---

## 8. Doc-level defects found while verifying (none of them is in the new artifacts)

1. **`docs/RL_STATUS.md:115-121` still has the mixed-row table the audit asked to fix.**
   It says "合并 19 行" but prints `2 → 9/0/5` and `4 → 5/4/5`, which are the **14-row**
   counts (6×2+12×4), while `8 → 9/4/6` is the 19-row count. Recomputed 19-row counts
   are **13/0/6**, **8/4/7**, **9/4/6**. Either the row set must be labelled or the
   counts replaced. Not yet done as of this verification.
2. **`docs/RL_STATUS.md:125` still says "早期 2 repair 3/5 胜"** for `16×4`.
   Recomputed: **4/5** (`9,10,17,18` win, `13` loses). The audit flagged this; still not
   corrected.
3. **`ANYTIME_AUDIT` §3 label typo**: the "LOO 最正" entry is written
   `+242.86%（6×2/10）`; the row actually responsible is **`12×4/10`** (recomputed;
   `6×2/10` gives +238.06 %). All the other LOO numbers and labels are correct.
4. **`ANYTIME_RESULTS` §6.2**: "per case 6×2 1.06" — recomputed ratio of means is
   **1.0548 → 1.05**. Trivial; the other case ratios (0.87, 1.01), the 0.956 overall
   ratio and the per-row range/median are correct.
5. **Table 1 `δ4` for `12×4/12`**: doc says `9.64`, exact value `9.6457` (the audit's
   appendix writes `9.65`). Trivial rounding disagreement between the two docs.

None of (1)–(5) affects the artifacts; (1) and (2) are the two corrections the audit
itself listed as "必须同步修正", and they are still outstanding.

---

## 9. Overclaims (stated plainly)

**A. Overclaim inside `artifacts/rl/alns_operator_anytime_metrics.json` (the serious one).**
Its `verdict`, `summary` and `protocol` present one-repair scores as two-repair scores and
compare 2-repair arms against a 1-repair random control. Concretely, the following may
**not** be quoted:

* `best_fixed_operator_vs_random: p = 0.0075, mean −13.64 %` — at equal budget p = 1.0,
  mean −4.40 %, 8/2/9. The "best fixed operator on train" *is* the random operator, and
  `fixed_op` runs exactly that operator (different RNG streams only), so this arm is the
  reference algorithm and its equal-budget null is what one should expect.
* `oracle_operator_vs_random: p = 0.0013` — fair-budget value is **p = 0.0127**; and the
  statistic is a min over 24 two-repair runs, so it is a ceiling, never a method result.
  Quote it as "headroom exists", never as "operators beat random".
* `selection_dividend_random_best2_vs_random: p = 0.0636, mean −11.14 %` — against an
  equal 2-repair random control it is **p = 0.648, mean −1.74 %**.
* `anytime_hybrid / drl_hybrid / long_op_hybrid vs random` (p = 0.0309 / 0.0963 /
  0.0075) — fair-budget p = 0.238 / 0.481 / 0.481. No significant hybrid effect.
* `"equal-repair comparison"`, `protocol.repairs: 2`, `fair_comparison_arms: every
  stochastic arm is a mean over 5 streams` — all three are inaccurate as applied
  (§5.1, §5.3).

**B. No overclaim in `ANYTIME_AUDIT.md` / `ANYTIME_RESULTS.md`.** Both docs explicitly
decline the significance conclusion, correctly flag the best-of-2 confound, correctly
flag the holdout mismatch, correctly flag the fleet-constrained 16×4 subset, and
correctly flag that the random control is mean-of-5 not best-of-5. Every number they
*do* report reproduces. Their two soft spots are the outstanding RL_STATUS edits
(§8.1–8.2) and one LOO label (§8.3), not the statistics.

**C. Nothing in the expanded artifact is an overclaim** — it stores no p-value and no
"significant" word. Its one numeric hazard is the 2-repair `mean_rel_pct` = +58.89 %,
which is a single-row artefact (§4.2) and should not be cited.

---

## 10. What is safe to claim after this verification

1. Old 19 rows, equal 8-repair budget: median δ = 0.00 %, **9/4/6**, sign p = 0.607 →
   no detectable quality difference. ✔
2. Old 19 rows, 2 repairs: **13/0/6**, win rate 68.4 % [43.45, 87.42], median −1.79 %,
   two-sided p = 0.167, mean +225.2 % dominated by `6×2/13` → directional, **not
   significant**. ✔ (unchanged)
3. Self-improvement saturation: 19/19 DRL rows at ≥ 99 % of own final by 6 repairs vs
   11/19 random (p = 0.0020, post-hoc, confounded by best-of-2). ✔
4. Expanded 35 rows: at 8 repairs **10/11/14**, median 0.00 %, p = 0.54; at 2 repairs
   **19/3/13**, median −0.23 %, p = 0.38 — i.e. the larger seed grid also finds **no
   quality advantage**, and it must be cited by median/counts, never by its +58.9 % mean. ✔
5. `16×4` claims must stay restricted to the fleet-unconstrained subset *and* now must
   acknowledge that adding the excluded tight-fleet starts **reverses the sign** at 6 and
   8 repairs (4/0/7, median +4.91 %). ✔ (new, unfavourable)
6. Operator anytime work: the only defensible statement is the **headroom** one —
   a per-instance oracle over the six destroy operators beats random at equal 2-repair
   budget (14/2/3, p = 0.0127, median −2.45 %), and it is an optimistic selection bound.
   The trained operator policy collapsed to the random operator (38/38 greedy picks) and
   shows **no** significant effect; `worth_keeping = false` is correct. ✔

---

## Appendix A — reproduction snippets (exact)

All run from the project root with the project venv (`.venv/bin/python`).

**A.1 Old 19-row tables (Table 2 / audit §1):**

```bash
.venv/bin/python - <<'EOF'
import json, math, numpy as np, statistics
rows=[r for r in json.load(open('artifacts/rl/alns_anytime.json'))['rows']
     +json.load(open('artifacts/rl/alns_anytime_16x4.json'))['rows'] if r.get('valid')]
def sign_p(w,l):
    n=w+l; k=min(w,l)
    return min(1.0, 2*sum(math.comb(n,i) for i in range(k+1))/2**n)
for k in (2,4,6,8):
    d=np.array([(r['drl_curve'][k//2]-r['random_curve_mean'][k])/r['random_curve_mean'][k]*100
                for r in rows])
    rng=np.random.default_rng(12345)                       # reseeded per checkpoint
    idx=rng.integers(0,len(d),(10000,len(d)))
    w,t,l=int((d<0).sum()),int((d==0).sum()),int((d>0).sum())
    print(k, f"n={len(d)} W/T/L={w}/{t}/{l} mean={d.mean():.4f}% median={np.median(d):.4f}% "
             f"trim={((d.sum()-d.min()-d.max())/(len(d)-2)):.4f}% "
             f"meanCI={np.round(np.percentile(d[idx].mean(1),[2.5,97.5]),2)} "
             f"medCI={np.round(np.percentile(np.median(d[idx],1),[2.5,97.5]),2)} "
             f"p={sign_p(w,l):.4f}")
EOF
```

**A.2 Expanded artifact (equal 8/8 budget):**

```bash
.venv/bin/python - <<'EOF'
import json, numpy as np
d=json.load(open('artifacts/rl/alns_anytime_expanded.json'))
v=[r for r in d['rows'] if r['valid']]
print(len(d['rows']), len(v), d['summary']['valid'], d['summary']['invalid'])
for k in (2,4,6,8):
    x=np.array([(r['drl_curve'][k//2]-r['random_curve_mean'][k])/r['random_curve_mean'][k]*100 for r in v])
    print(k, len(x), int((x<0).sum()), int((x==0).sum()), int((x>0).sum()), x.mean(), np.median(x))
EOF
```

**A.3 Operator metrics — artifact convention vs equal 2-repair:**

```bash
.venv/bin/python - <<'EOF'
import json, numpy as np
d=json.load(open('artifacts/rl/alns_operator_anytime_metrics.json'))
R=[r for r in d['rows'] if r['valid']]
for arm in ('fixed_op','op_oracle','random_best2','anytime_hybrid','drl_hybrid'):
    last=len(R[0]['arms'][arm])-1
    for tag,ia,ib in (('artifact idx1', 1, 1), ('equal 2-repair', last, 2)):
        a=np.array([(r['arms'][arm][ia]-r['arms']['random'][ib])/r['arms']['random'][ib]*100 for r in R])
        print(f'{arm:14s} {tag:14s} W/T/L={int((a<0).sum())}/{int((a==0).sum())}/{int((a>0).sum())} '
              f'mean={a.mean():.2f}% median={np.median(a):.2f}%')
EOF
```

**A.4 No-Graph / start provenance (read-only re-instantiation, ~1 s):**

```bash
PYTHONPATH=src .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'scripts')
import _bootstrap
from train_rl_alns_ruin import evaluate
from run_alns import repair_priority
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
for c,v,sd in [(16,4,11),(16,4,14),(16,4,15),(16,4,16),(16,4,12)]:
    inst=semi_real_instance(seed=sd,n_coils=c,n_vehicles=v)
    act=max_feasible_fleet(inst)
    if len(act)<len(inst['vehicles']): inst=with_active_fleet(inst,act)
    due={o['id']:o['due'] for o in inst['orders']}
    jo={j['id']:j['order'] for j in inst['jobs']}
    order=sorted(jo,key=lambda j:(due[jo[j]],j))
    e=evaluate(inst,order); rep,src=repair_priority(inst,order)
    print(sd, len(inst['vehicles']), e is not None, src, (evaluate(inst,rep)[1] if (e is None and rep) else None))
EOF
```
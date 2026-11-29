# Steel-Coil Integrated Scheduling: Unified CP Model, Replay Checker, and Operator-Pool LNS

Reference implementation for:

> **Steel-Coil Scheduling**

The repository poses coil production, intermediate buffering, deck loading, and
yard transport on a single discrete time axis as one constraint program
(`FullModel`), pairs it with an independent replay checker (`replay_full`,
constraint families C1–C13), and adds an operator-pool large neighborhood search
over `(π, w)` priority-window solutions. The exact side is solved with a
lexicographic staged CP-SAT protocol. Every schedule reported by any entry
point is validated by the checker before it is counted.

## Requirements

- Python **3.10+** (developed on 3.12; the code uses `X | None` syntax)
- [OR-Tools](https://developers.google.com/optimization) **9.15.6755**
  (pinned — all reported results use this version, single search worker)
- `numpy`, `matplotlib` — figures only

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

All commands below assume the repo root and run as
`PYTHONPATH=src .venv/bin/python scripts/<script>.py`
(`PYTHONPATH=src:scripts` for scripts that import other scripts, such as the
audit and comparison drivers).

## Repository layout

| Path | Contents |
|---|---|
| `src/steel_coil_scheduling/model/` | Unified CP model (`unified.py`: `FullModel`, tier expressions, staged solve hooks) and machine sequencing |
| `src/steel_coil_scheduling/heuristic/` | Constructive rule, operator-pool LNS (`alns.py`), fleet normalization (`fleet.py`) |
| `src/steel_coil_scheduling/verification/` | Independent replay checker (`replays.py`, C1–C13), U3 causal attribution |
| `src/steel_coil_scheduling/geometry/`, `catalog/` | 2D deck-loading certificates and the enumerated pattern catalog Λ_v |
| `src/steel_coil_scheduling/data/` | Synthetic instance generator (`generator.semi_real_instance`) |
| `scripts/` | Experiment entry points (below) |
| `tests/` | Pytest suite, incl. replay-consistency tests |
| `artifacts/` | Verification evidence and run outputs |
| `docs/` | Data dictionary, closure scope, requirement traceability, figure captions |

## Reproducing the paper's experiments

The instance protocol is fixed: 15 seeds per scale, an identical 120 s budget,
fleet normalized by `max_feasible_fleet` (the three capped seeds are disclosed
in the paper), and a **single** CP-SAT worker throughout.

| Result | Command |
|---|---|
| Table I — stage-wise failure analysis | `PYTHONPATH=src:scripts .venv/bin/python scripts/eval_decoupled.py` |
| Table II — rule / operator-pool LNS / unified CP-SAT | `PYTHONPATH=src:scripts .venv/bin/python scripts/compare_methods.py --cases 6x2,8x2,10x3,12x4 --seeds 0,1,2,3,4,5,6,7,9,10,11,12,13,14,20 --budget 120 --out artifacts/runs/method_compare_e3.json` |
| Staged lexicographic exact solve (per scale) | `PYTHONPATH=src:scripts .venv/bin/python scripts/compare_staged.py 12x4 15` |
| Logic-based Benders baseline (negative result) | `PYTHONPATH=src:scripts .venv/bin/python scripts/compare_lbbd.py 15 12x4` |
| Due-date tightness sweep | `PYTHONPATH=src:scripts .venv/bin/python scripts/tightness_sweep.py` |
| Operator-pool ablation | `PYTHONPATH=src:scripts .venv/bin/python scripts/ablate_alns.py` |
| Single search run | `PYTHONPATH=src .venv/bin/python scripts/run_alns.py --cases 12x4 --seeds 0` |
| Single exact solve (with replay) | `PYTHONPATH=src:scripts .venv/bin/python scripts/run_scale.py 12 4 120` |
| Model closure suite (7 variants) | `PYTHONPATH=src:scripts .venv/bin/python scripts/run_unified.py` |
| Gantt figure | `PYTHONPATH=src .venv/bin/python scripts/run_gantt.py 6 2 30` |

Wall-clock-bounded runs (exact solves) are sensitive to CPU contention: run
them **serially**, one process at a time. The search terminates on a decode
budget and is load-invariant.

## Verification

```bash
PYTHONPATH=src:scripts .venv/bin/python -m pytest -q
```

The suite covers the CP encoding, the replay checker's sensitivity (adversarial
negative controls) and specificity (decision-layer consistency audits), and
replay-validity of heuristic solutions. One replay limitation of the
constructive heuristic at a 12-coil, six-vehicle configuration is marked
`xfail` in the suite, with the failing constraint family named in the reason.

Modeling scope — integer time ticks, a finite route-template set, an enumerated
2D deck catalog, single shared hub, synthetic instances — is defined in
[docs/CLOSURE_SCOPE.md](docs/CLOSURE_SCOPE.md); field semantics in
[docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md); requirement-to-constraint
traceability in [docs/REQUIREMENT_TRACEABILITY.md](docs/REQUIREMENT_TRACEABILITY.md).

## Terminology (paper ↔ code)

| Paper term | Code |
|---|---|
| unified constraint formulation | `model/unified.py::FullModel` |
| independent replay checker (C1–C13) | `verification/replays.py::replay_full` |
| operator-pool LNS | `heuristic/alns.py` (solution = `(π, w)`) |
| staged lexicographic solve | `FullModel.minimize_tier` / `FullModel.add_tier_bound` |
| scalarised objective F = A·U₁+Q·U₂+Ũ₃ | `model/unified.py::lexical_scalar`, `scalar_objective` |
| constructive rule (SPT / nearest) | `heuristic/` constructive baseline |
| enumerated deck catalog Λ_v | `catalog/` + `geometry/loading.py` |
| fleet cap | `heuristic/fleet.py::max_feasible_fleet` |

## Citing

```bibtex
@inproceedings{steelcoil2026,
  author    = {Author, First A. and Author, Second B.},
  title     = {Steel-Coil Scheduling},
  booktitle = {Proceedings of the IEEE International Conference on Computer Supported
               Cooperative Work in Design (the venue)},
  year      = {2026},
  note      = {Reference implementation}
}
```

(The author list is a placeholder pending submission; replace it when citing.)

## License

MIT — see [LICENSE](LICENSE).

## 快速开始（中文）

本仓库是上文的参考实现：统一 CP 模型（`FullModel`）+ 独立 replay 判定器
（C1–C13）+ 算子池 LNS（`(π, w)` 优先级窗口解）+ 分阶段字典序精确求解。

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHONPATH=src:scripts .venv/bin/python scripts/compare_methods.py \
    --cases 6x2,12x4 --seeds 0,1,2 --budget 120   # 复现方法对比
PYTHONPATH=src:scripts .venv/bin/python -m pytest -q            # 核验套件
```

精确求解是**墙钟受限**的：请串行运行，不要并行；搜索按解码预算终止，不受负载影响。
模型成立范围见 [docs/CLOSURE_SCOPE.md](docs/CLOSURE_SCOPE.md)。
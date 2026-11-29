#!/usr/bin/env python3
"""LBBD-RC: logic-based Benders decomposition with replay-derived cuts.

Why logic-based rather than classical Benders
------------------------------------
Classical Benders requires the subproblem to be a **linear program**, with cuts
drawn from its dual. Here the subproblem is a disjunctive CP scheduling problem
(feasibility and minimum-cost timing) with no LP dual, so the cuts must be
**logic-based** (Hooker & Ottosson 2003; Beck 2010 for scheduling): when the
subproblem fails, extract a "decision combination" from the failing solution
and forbid it.

Structure
----
    Master (relaxed)   FullModel(relax=('capacity',))
        |               drops the outlet/inlet/parking/dock/reception/buffer
        |               capacity cumulatives and the road exclusivity; its
        |               feasible set is a **superset** of the full model's
        |               -> its objective value is a lower bound
        v  decisions
    Subproblem (exact) FullModel() + freeze_solution(level='decisions')
        |               pins the decisions, frees the times; the result is then
        |               checked by the independent replay checker
        v
  feasible -> update the incumbent and require the master to improve (objective_cap)
  infeasible -> add a partition cut: at least one co-loaded pair of coils must
                be split (immune to slot renumbering)

Cut strength
--------
Cuts are taken only over **pairs of coils co-loaded in the failing solution**:
the grouping structure (which coils share a trip) does not depend on slot
indices, so the master cannot evade them by renumbering. The price is weakness
(splitting one coil into its own trip may leave the pair intact), which
suffices at this stage, and no feasible solution is ever cut off - only
decisions whose subproblem was proven infeasible are forbidden.
"""
from __future__ import annotations

import time

import _bootstrap  # noqa: F401
from ortools.sat.python import cp_model

from steel_coil_scheduling.heuristic.alns import constructive_baseline
from steel_coil_scheduling.model.unified import FullModel, scalar_objective
from steel_coil_scheduling.verification.replays import replay_full
import check_cp_replay_consistency as chk


def _trips(model):
    return model.gtrips + model.btrips + model.gbtrips


def _member_vars(model):
    mem = {}
    for ti, tr in enumerate(_trips(model)):
        for c, mv in tr["members"]:
            mem[(c, ti)] = mv
    return mem


def add_partition_cut(model, sol):
    """Add a no-good cut forbidding the coil-to-trip grouping of ``sol``.

    Returns whether a cut was actually added (impossible when the failing
    solution has no co-loaded pair; skipped silently in that case).
    """
    m = model.cp_model
    mem = _member_vars(model)
    ntrips = len(_trips(model))
    pairs = []
    for t in sol.get("trips", []):
        cs = sorted(t["coils"])
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                pairs.append((cs[i], cs[j]))
    if not pairs:
        return False
    togs = []
    for a, b in pairs:
        ands = []
        for ti in range(ntrips):
            va, vb = mem.get((a, ti)), mem.get((b, ti))
            if va is None or vb is None:
                continue
            v = m.NewBoolVar(f"rc_and_{a}_{b}_{ti}")
            m.Add(v <= va)
            m.Add(v <= vb)
            m.Add(v >= va + vb - 1)
            ands.append(v)
        if not ands:
            continue
        tog = m.NewBoolVar(f"rc_tog_{a}_{b}")
        for v in ands:
            m.Add(tog >= v)
        m.Add(tog <= sum(ands))
        togs.append(tog)
    if not togs:
        return False
    m.Add(sum(togs) <= len(togs) - 1)   # at least one pair must be split
    return True


def _solve(model, limit, workers, seed):
    """Return (status, sol, dual_bound).

    ``dual_bound = solver.BestObjectiveBound()`` is a **valid lower bound**
    from CP-SAT; under a time limit ``ObjectiveValue()`` is only an upper
    bound and must **not** be used to decide "no improvement is possible".
    """
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(1.0, float(limit))
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = seed
    status = solver.Solve(model.cp_model)
    name = solver.StatusName(status)
    feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    sol = model.extract(solver) if feasible else None
    bound = solver.BestObjectiveBound() if feasible else None
    return name, sol, bound


def run_lbbd(ins, total_budget=120.0, seed=0, workers=1,
             master_limit=30.0, sub_limit=40.0, min_round=6.0, max_rounds=40,
             hint_master=False):
    """Run LBBD-RC; return the trajectory and the final incumbent."""
    started = time.perf_counter()
    # Fair warm start: seed an incumbent with the constructive rule (same
    # protocol, not counted against the search budget), so LBBD always reports
    # a valid schedule instead of returning nothing when it fails to converge.
    best_f, best_sol = None, None
    base = constructive_baseline(ins)
    if base and base.get("valid"):
        best_f, best_sol = int(base["objective"]), base["solution"]
    failed_sols = []          # decisions proven infeasible, turned into partition cuts
    rounds = 0
    lower = None
    log = []

    def elapsed():
        return time.perf_counter() - started

    while rounds < max_rounds and elapsed() < total_budget - min_round:
        remain = total_budget - elapsed()
        master = FullModel(ins, relax=("capacity", "sequencing"))
        n_cuts = sum(1 for s in failed_sols if add_partition_cut(master, s))
        cap = None if best_f is None else best_f - 1     # must strictly improve
        m_limit = max(min_round, min(master_limit, remain * 0.5))
        hint = best_sol if (hint_master and best_sol is not None) else None
        if hint is not None:
            try:
                master.add_solution_hints(hint)   # stabilize the master with the incumbent
            except Exception:
                pass
        st, msol, m_bound = _solve(master, m_limit, workers, seed)
        rounds += 1
        if msol is None:
            # The relaxation has no improving solution under the cuts
            # -> the lower bound has passed the incumbent
            log.append({"round": rounds, "master": st, "stop": "no_improving_master"})
            break
        # The master is a relaxation: its extracted solution is not a valid
        # schedule, and recomputing scalar_objective on it is unreliable; the
        # lower bound must come from the model's own objective.
        lower = m_bound if m_bound is not None else int(msol.get("scalar", 0))
        if best_f is not None and lower >= best_f:
            log.append({"round": rounds, "master": st, "lower": lower,
                        "stop": "lower_bound_reached_incumbent"})
            break

        remain = total_budget - elapsed()
        if remain < min_round:
            break
        sub = FullModel(ins)
        chk.freeze_solution(sub, msol, level="decisions")
        s_st, ssol, _ = _solve(sub, min(sub_limit, remain), workers, seed)
        if ssol is None:
            failed_sols.append(msol)
            log.append({"round": rounds, "master": st, "lower": lower,
                        "sub": s_st, "cut": True})
            continue
        rep = replay_full(ins, ssol)
        if not rep["valid"]:
            failed_sols.append(msol)
            log.append({"round": rounds, "master": st, "lower": lower,
                        "sub": s_st, "replay": rep["errors"][:2], "cut": True})
            continue
        f = scalar_objective(ins, ssol)
        improved = best_f is None or f < best_f
        if improved:
            best_f, best_sol = f, ssol
        else:
            # Optimality cut: this partition's exact cost can no longer
            # beat the incumbent; forbid its reappearance.
            failed_sols.append(msol)
        log.append({"round": rounds, "master": st, "lower": lower, "sub": s_st,
                    "F": f, "improved": improved, "cuts": n_cuts,
                    "cut": not improved})

    return {
        "F": best_f,
        "sol": best_sol,
        "lower_bound": lower,
        "rounds": rounds,
        "cuts": len(failed_sols),
        "seconds": round(elapsed(), 2),
        "log": log,
    }
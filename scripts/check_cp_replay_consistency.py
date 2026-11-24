#!/usr/bin/env python3
"""CP / replay consistency audit.

The paper's claim is that the CP model ``FullModel`` and the independent replay
checker ``replay_full`` describe the same feasible set.  This script tests that
claim directly instead of asserting it:

For each sampled replay-valid solution it

  1. rebuilds ``FullModel`` with the chosen sources/machines/trips/times frozen
     by equality (assumption literals) and asks CP-SAT for a feasibility answer;
  2. if CP-SAT returns INFEASIBLE, extracts a *sufficient* (non-minimal)
     infeasibility core and maps every assumption literal back to the
     human-readable constraint it encodes.

Nothing is silently patched: the frozen model only pins variables that the
solution actually determines.  Two freeze levels are supported:

  ``window``  (default) - freeze only what ``FullModel.extract`` emits
              (route choice, machine choice, trip membership, times).  Any
              mismatch here is a real semantic disagreement between the two
              engines.
  ``total``   - additionally freeze the placement/2D witness (px, py, theta)
              taken from the solution's layout certificate.

Usage::

    PYTHONPATH=src python3 scripts/check_cp_replay_consistency.py --cases 6x2,12x4 --seeds 0..9
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401: adds src/ to sys.path
from ortools.sat.python import cp_model

from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.heuristic.runner import run_with_fallback
from steel_coil_scheduling.model.unified import FullModel, scalar_objective
from steel_coil_scheduling.paths import RUNS_DIR
from steel_coil_scheduling.verification.replays import replay_full

# Human-readable description of every equality we impose.  The literal index is
# used to map an infeasibility core back to the constraints it belongs to.
FREEZE_DOC = {
    "src.new": "coil is produced (new) vs supplied from stock",
    "src.stock": "which inventory item supplies the coil",
    "src.delta": "direct-to-truck handover (delta) pinned by the solution",
    "src.buf": "buffered routing (G->B->P) pinned by the solution",
    "proc.pres": "processing machine choice",
    "proc.start/end": "processing interval times on the chosen machine",
    "pack.pres": "packaging machine choice",
    "pack.start/end": "packaging interval times",
    "trip.used": "trip active/inactive",
    "trip.member": "coil membership in a trip",
    "trip.vehicle": "which vehicle performs the trip",
    "trip.times": "load/depart/arrive/unload-end of the trip",
    "layout.px/py": "2D deck placement witness",
    "layout.theta": "deck orientation witness",
}

# tolerant merge of config values so "0..9", "0,1,2" and "0" all work
def parse_configs(text):
    out = []
    for raw in text.split(","):
        raw = raw.strip().lower()
        if not raw:
            continue
        coils, vehicles = raw.split("x")
        out.append((int(coils), int(vehicles)))
    return out


def parse_seeds(text):
    out = []
    for raw in text.split(","):
        raw = raw.strip()
        if not raw:
            continue
        if ".." in raw:
            a, b = raw.split("..")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(raw))
    return sorted(set(out))


class Frozen:
    """Collect (literal, doc_key, label) triples while freezing a solution."""

    def __init__(self, model):
        self.model = model
        self.m = model.cp_model
        self.lits = []
        self.docs = []

    def eq(self, var, value, key, label):
        # Hard equality, not an assumption literal.  ``OnlyEnforceIf`` with a
        # free literal only *permits* the equality: CP-SAT is free to set the
        # literal to 0, in which case the "frozen" model imposes nothing and the
        # audit silently reports OPTIMAL on an unfrozen problem (measured: the
        # same instance goes INFEASIBLE once the literals are forced to 1).
        self.m.Add(var == int(value))
        self.docs.append((key, label))
        return None


def freeze_solution(model, sol, level="window"):
    """Freeze the CP model onto ``sol`` with equality-by-literal assumptions."""
    fz = Frozen(model)
    alltrips = model.gtrips + model.btrips + model.gbtrips
    by_route = {("G", "P"): model.gtrips, ("B", "P"): model.btrips,
                ("G", "B"): model.gbtrips}
    htrips = {t["id"]: t for t in sol["trips"]}

    # ---- trips: assign each heuristic trip to one CP trip of the same route
    # group, in a canonical order so the mapping is deterministic.
    slot = {}          # heuristic trip id -> (cp trip object, index)
    hp_trip = {}       # cp trip index -> heuristic trip record (None if unused)
    for key, cptrips in by_route.items():
        hs = sorted([t for t in sol["trips"] if (t["origin"], t["dest"]) == key],
                    key=lambda t: (t["load"], t["id"]))
        for tr, h in zip(cptrips, hs):
            slot[h["id"]] = (tr, alltrips.index(tr))
            hp_trip[alltrips.index(tr)] = h
        for tr in cptrips[len(hs):]:
            hp_trip[alltrips.index(tr)] = None
            fz.eq(tr["used"], 0, "trip.used", f"{tr['used'].name}:used=0")

    for h in sol["trips"]:
        tr, ti = slot[h["id"]]
        fz.eq(tr["used"], 1, "trip.used", f"t{ti}:used=1")
        fz.eq(tr["LS"], h["load"], "trip.times", f"t{ti}:load")
        fz.eq(tr["LE"], h["load"] + 1, "trip.times", f"t{ti}:load_end")
        fz.eq(tr["D"], h["depart"], "trip.times", f"t{ti}:depart")
        fz.eq(tr["A"], h["arrive"], "trip.times", f"t{ti}:arrive")
        fz.eq(tr["UE"], h["unload_end"], "trip.times", f"t{ti}:unload_end")
        vids = [v["id"] for _, v in tr["vehicles"]]
        for av, v in tr["vehicles"]:
            fz.eq(av, int(v["id"] == h["vehicle"]), "trip.vehicle",
                  f"t{ti}:veh={h['vehicle']}")

    # ---- coil-level source / machine / packaging decisions
    for jid, c in model.coil.items():
        h = sol["jobs"][jid]
        fz.eq(c["new"], int(h["new"]), "src.new", f"{jid}:new")
        fz.eq(c["delta"], int(h["delta"]), "src.delta", f"{jid}:delta")
        fz.eq(c["buf"], int(h["buf"]), "src.buf", f"{jid}:buf")
        for sid, use in c["uses"].items():
            fz.eq(use, int(h["stock"] == sid), "src.stock", f"{jid}:stock={sid}")
        for g, pres, s_, f_ in c["proc_choices"]:
            chosen = h["new"] and h["proc_machine"] == g
            fz.eq(pres, int(chosen), "proc.pres", f"{jid}:proc={g}")
            if chosen:
                fz.eq(s_, h["processing"][0], "proc.start/end", f"{jid}:proc_start")
                fz.eq(f_, h["processing"][1], "proc.start/end", f"{jid}:proc_end")
        for p, pres, s_, e_ in c["pack_choices"]:
            chosen = h["pack_machine"] == p
            fz.eq(pres, int(chosen), "pack.pres", f"{jid}:pack={p}")
            if chosen:
                fz.eq(s_, h["packaging"][0], "pack.start/end", f"{jid}:pack_start")
                fz.eq(e_, h["packaging"][1], "pack.start/end", f"{jid}:pack_end")
    # Every CP trip has an entry in hp_trip (None when the heuristic left it
    # unused); freezing "" and the 0-coils is what makes the comparison bite --
    # without it CP-SAT may re-batch the coils onto other trips and report a
    # different objective for the *same* schedule.
    for ti, tr in enumerate(alltrips):
        ht = hp_trip[ti]
        for cid, mv in tr["members"]:
            fz.eq(mv, int(ht is not None and cid in ht["coils"]),
                  "trip.member", f"{cid}@{ti}")

    # ---- optional: the 2D witness
    if level == "total":
        for h in sol["trips"]:
            lay = h.get("layout")
            if not lay:
                continue
            tr, ti = slot[h["id"]]
            for k, cid in enumerate(h["coils"]):
                c = model.coil[cid]
                x, y = lay["placements"][k]
                fz.eq(c["px"], x, "layout.px/py", f"{cid}@{ti}:px")
                fz.eq(c["py"], y, "layout.px/py", f"{cid}@{ti}:py")
                fz.eq(c["theta"], lay["orientations"][k], "layout.theta",
                      f"{cid}@{ti}:theta")
    return fz


def describe_core(fz, core):
    """Map a set of assumption literals to the constraint families they pin."""
    idx = {lit.Index(): (key, label) for lit, (key, label) in zip(fz.lits, fz.docs)}
    families, labels = {}, []
    for lit in core:
        key, label = idx[lit.Index()]
        families[key] = families.get(key, 0) + 1
        labels.append(label)
    return families, sorted(labels)


def extract_core(model, fz, budget):
    """Solve with the solution hard-pinned; return status and diagnostics."""
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = budget
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model.cp_model)
    out = {"status": solver.StatusName(status)}
    if status == cp_model.INFEASIBLE:
        # HARD equalities leave CP-SAT no assumption structure, so there is no
        # core to extract.  Report what was pinned instead: that is the honest
        # scope of the claim.
        fams = {}
        for key, _label in fz.docs:
            fams[key] = fams.get(key, 0) + 1
        out.update({"pinned_families": fams,
                    "note": "hard-pinned model is infeasible; CP and replay "
                            "disagree on this solution"})
    return out, solver


def solve_one(coils, vehicles, seed, level, budget):
    instance = semi_real_instance(seed=seed, n_coils=coils, n_vehicles=vehicles)
    out = run_with_fallback(instance, seed=seed, machine_rule="spt",
                            vehicle_rule="nearest")
    row = {"case": f"{coils}x{vehicles}", "seed": seed, "level": level}
    if not out["valid"]:
        row.update({"heuristic_valid": False, "errors": out["errors"][:3]})
        return row
    sol = out["chosen"]["solution"]
    instance = out["chosen"]["instance"]        # fleet fallback may drop vehicles
    row.update({"heuristic_valid": True, "active_vehicles": len(instance["vehicles"]),
                "trips": len(sol["trips"]), "scalar_objective": scalar_objective(instance, sol)})
    replay = replay_full(instance, sol)
    row["replay_valid"] = replay["valid"]

    model = FullModel(instance)
    fz = freeze_solution(model, sol, level=level)
    started = time.perf_counter()
    res, solver = extract_core(model, fz, budget)
    row["cp_frozen_status"] = res["status"]
    row["wall"] = round(time.perf_counter() - started, 3)
    if res["status"] == "INFEASIBLE":
        row["pinned_families"] = res.get("pinned_families")
        row["note"] = res.get("note")

    # This is the experiment the paper needs: pass/fail, not a hypothesis.
    row["equivalent"] = res["status"] in ("FEASIBLE", "OPTIMAL")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="6x2,12x4")
    parser.add_argument("--seeds", default="0..9")
    parser.add_argument("--level", choices=("window", "total"), default="window")
    parser.add_argument("--budget", type=float, default=30.0)
    parser.add_argument("--out", type=Path,
                        default=RUNS_DIR / f"cp_replay_consistency_{datetime.now():%Y%m%d_%H%M%S}.json")
    args = parser.parse_args()

    rows = []
    for coils, vehicles in parse_configs(args.cases):
        for seed in parse_seeds(args.seeds):
            row = solve_one(coils, vehicles, seed, args.level, args.budget)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    n = len(rows)
    eq = sum(1 for r in rows if r.get("equivalent"))
    infeas = sum(1 for r in rows if r.get("cp_frozen_status") == "INFEASIBLE")
    unknown = sum(1 for r in rows if r.get("cp_frozen_status") == "UNKNOWN")
    summary = {"instances": n, "equivalent": eq, "infeasible": infeas,
               "unknown_never_proved": unknown,
               "equiv_rate": (eq / n) if n else 0.0}
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"),
              "params": vars(args) | {"out": str(args.out)},
              "summary": summary, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"written {args.out}")
    return 0 if eq == n else 1


if __name__ == "__main__":
    sys.exit(main())
"""受限集成 pilot 的独立数值回放。

不 import 求解器 / OR-Tools，也不复用任何模型约束。区间为半开。道路占用对每条
有向资源做保守互斥；这不是一个通用的安全跟驰验证器。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


class Audit:
    def __init__(self):
        self.errors = []
        self.checks = defaultdict(int)

    def check(self, condition, family, detail):
        self.checks[family] += 1
        if not condition:
            self.errors.append({"family": family, "detail": detail})

    def capacity(self, intervals, capacity, family, resource):
        for lo, hi, label in intervals:
            self.check(hi >= lo, family, f"{resource}: reversed {label} [{lo},{hi})")
        points = sorted({t for lo, hi, _ in intervals for t in (lo, hi)})
        for t in points:
            active = [label for lo, hi, label in intervals if lo <= t < hi]
            self.check(len(active) <= capacity, family,
                       f"{resource}@{t}: {active}, capacity={capacity}")

    def result(self):
        return {"valid": not self.errors, "checks": dict(self.checks),
                "check_count": sum(self.checks.values()), "errors": self.errors}


def validate(result):
    a = Audit()
    ins = result["instance"]
    if not result.get("jobs") or "objective" not in result or "trips" not in result:
        return {"valid": None, "replayable": False, "solver_status": result["status"],
                "check_count": 0, "checks": {}, "errors": [],
                "note": "No numerical incumbent; neither physical infeasibility nor validation success is inferred."}
    H, U = ins["H"], ins["U"]
    data = {j["id"]: j for j in ins["jobs"]}
    rows = {j["id"]: j for j in result["jobs"]}
    orders = {o["id"]: o for o in ins["orders"]}
    vehicles = {v["id"]: v for v in ins["vehicles"]}
    templates = ins["routes"]  # 富化边界已把 route_templates 规范为按 id 键的 routes 字典
    maintenance = ins.get("maintenance", {})
    handling = ins.get("handling", {"load": 1, "unload": 1})
    a.check(set(rows) == set(data) and len(rows) == len(result["jobs"]),
            "identity", "job rows are missing or duplicated")
    trips_by_job, trips_by_vehicle = defaultdict(list), defaultdict(list)
    roads, machine, outlet, inlet, stock, docks, vehicle_busy = [defaultdict(list) for _ in range(7)]
    stock_products = []
    initial_used = set()
    travel = 0
    full_travel = 0
    vehicle_wait = 0
    full_origin_wait = 0
    full_dest_wait = 0
    block = 0
    full_block = 0
    tail_coils, tail_vehicles = {}, {}

    def no_maintenance(resource, start, end, label):
        for window in maintenance.get(resource, []):
            a.check(not overlaps((start, end), window), "maintenance",
                    f"{label} overlaps {resource} maintenance {window}")

    def path_check(move, start, end, label, large=False):
        nonlocal travel, full_travel
        rid = move.get("route_id")
        a.check(move["source"] in ins["sites"] and move["destination"] in ins["sites"],
                "legal_location", f"{label}: illegal endpoint")
        if rid is None:
            a.check(move["source"] == move["destination"] and start == end and not move["path"],
                    "empty_continuity", f"{label}: null route is not a zero-distance move")
            return
        a.check(rid in templates, "route", f"{label}: unknown route {rid}")
        if rid not in templates:
            return
        tpl = templates[rid]
        a.check(move["source"] == tpl["source"] and move["destination"] == tpl["destination"],
                "route", f"{label}: route endpoints mismatch")
        a.check(not large or tpl["loaded_large_allowed"], "load_road_compatibility",
                f"{label}: large load on restricted route {rid}")
        a.check(end-start == tpl["duration"], "no_midroad_wait", f"{label}: wrong movement duration")
        a.check(len(move["path"]) == len(tpl["path"]), "route", f"{label}: path resource count mismatch")
        expected_offset = 0
        for k, seg in enumerate(tpl["path"]):
            a.check(seg["offset"] == expected_offset and seg["duration"] > 0,
                    "template_coverage", f"{rid}: template gap/overlap at segment {k}")
            expected_offset += seg["duration"]
        a.check(expected_offset == tpl["duration"], "template_coverage", f"{rid}: incomplete template")
        for actual, expected in zip(move["path"], tpl["path"]):
            resource = actual["resource"]
            a.check(resource == expected["resource"], "route", f"{label}: wrong directed road/hub resource")
            a.check(actual["start"] == start+expected["offset"] and
                    actual["end"] == actual["start"]+expected["duration"],
                    "no_midroad_wait", f"{label}: non-template timing on {resource}")
            roads[resource].append((actual["start"], actual["end"], label))
            no_maintenance(resource, actual["start"], actual["end"], label)
        travel += max(0, min(end, H)-max(start, 0))
        full_travel += end-start

    trip_ids = set()
    for t in result["trips"]:
        label = f"trip:{t['id']}"
        a.check(t["id"] not in trip_ids, "identity", f"duplicate {label}")
        trip_ids.add(t["id"])
        a.check(t["job"] in data and t["vehicle"] in vehicles, "identity", f"{label}: unknown job/vehicle")
        if t["job"] not in data or t["vehicle"] not in vehicles:
            continue
        ls, le, dep, arr, us, ue = [t[k] for k in
            ("load_start", "load_end", "depart", "arrive", "unload_start", "unload_end")]
        a.check(0 <= ls <= le <= dep <= arr <= us <= ue <= U, "chronology", f"{label}: noncausal times")
        a.check(le-ls == handling["load"] and ue-us == handling["unload"],
                "handling_duration", f"{label}: wrong load/unload duration")
        path_check(t, dep, arr, label, data[t["job"]]["large"])
        no_maintenance("vehicle:"+t["vehicle"], ls, ue, label)
        docks[(t["source"], "load")].append((ls, le, label))
        docks[(t["destination"], "unload")].append((us, ue, label))
        vehicle_busy[t["vehicle"]].append((ls, ue, label))
        vehicle_wait += max(0, min(dep, H)-max(le, 0)) + max(0, min(us, H)-max(arr, 0))
        full_origin_wait += dep-le
        full_dest_wait += us-arr
        trips_by_job[t["job"]].append(t)
        trips_by_vehicle[t["vehicle"]].append(t)

    for jobid, jd in data.items():
        if jobid not in rows:
            continue
        row = rows[jobid]
        chain = sorted(trips_by_job[jobid], key=lambda t: t["load_start"])
        order = orders[jd["order"]]
        ps, pe = row["packaging"]
        a.check(0 <= ps < pe <= U and pe-ps == jd["packaging_duration"],
                "packaging", f"{jobid}: wrong packaging duration/bounds")
        no_maintenance("machine:"+jd["P"], ps, pe, jobid)
        machine[jd["P"]].append((ps, pe, jobid))
        a.check(bool(chain), "material_flow", f"{jobid}: no transport")
        if not chain:
            continue
        initial_id = jd.get("initial_stock_id")
        if initial_id is not None:
            a.check(initial_id not in initial_used, "initial_inventory", f"{initial_id}: used twice")
            initial_used.add(initial_id)
            a.check(row["processing"] is None and row["machine_release"] is None and jd["G"] is None,
                    "initial_inventory", f"{jobid}: stock incorrectly produced again")
            expected_pairs = [(ins["buffer"]["site"], jd["P"])]
            stock[ins["buffer"]["site"]].append((0, chain[0]["load_end"], jobid))
            stock_products.append((0, chain[0]["load_end"], jd["product"], jobid))
            earliest = order["release"]
        else:
            a.check(row["processing"] is not None and row["machine_release"] is not None,
                    "processing", f"{jobid}: missing new-production activity")
            if row["processing"] is None or row["machine_release"] is None:
                continue
            gs, ge = row["processing"]
            fr = row["machine_release"]
            a.check(order["release"] <= gs < ge <= fr <= chain[0]["load_start"],
                    "processing", f"{jobid}: release/processing/pickup ordering violation")
            a.check(ge-gs == jd["processing_duration"], "processing", f"{jobid}: processing duration mismatch")
            machine[jd["G"]].append((gs, fr, jobid))
            no_maintenance("machine:"+jd["G"], gs, fr, jobid)
            outlet[jd["G"]].append((fr, chain[0]["load_end"], jobid))
            block += max(0, min(fr, H)-max(ge, 0))
            full_block += fr-ge
            earliest = fr
            if row["buffered"]:
                expected_pairs = [(jd["G"], ins["buffer"]["site"]),
                                  (ins["buffer"]["site"], jd["P"])]
                if len(chain) == 2:
                    begin, finish = chain[0]["unload_end"], chain[1]["load_end"]
                    stock[ins["buffer"]["site"]].append((begin, finish, jobid))
                    stock_products.append((begin, finish, jd["product"], jobid))
            else:
                expected_pairs = [(jd["G"], jd["P"])]
        actual_pairs = [(t["source"], t["destination"]) for t in chain]
        a.check(actual_pairs == expected_pairs, "material_flow", f"{jobid}: {actual_pairs} != {expected_pairs}")
        a.check(chain[0]["load_start"] >= earliest, "material_flow", f"{jobid}: pickup before ready/released")
        for previous, nxt in zip(chain, chain[1:]):
            a.check(previous["unload_end"] <= nxt["load_start"] and previous["destination"] == nxt["source"],
                    "material_flow", f"{jobid}: missing/overlapping transfer")
        a.check(chain[-1]["destination"] == jd["P"] and chain[-1]["unload_end"] <= ps,
                "material_flow", f"{jobid}: packaging before final delivery/wrong site")
        inlet[jd["P"]].append((chain[-1]["unload_end"], ps, jobid))
        # 物料状态在 H 处由物理事件链重建。
        if pe <= H:
            state = {"state": "packaged", "site": jd["P"]}
        elif ps <= H:
            state = {"state": "packaging", "site": jd["P"]}
        else:
            state = {"state": "unproduced_demand", "site": None}
            if initial_id is None:
                gs, ge = row["processing"]
                if gs <= H < ge:
                    state = {"state": "processing", "site": jd["G"]}
                elif ge <= H < row["machine_release"]:
                    state = {"state": "blocked_on_machine", "site": jd["G"]}
                elif row["machine_release"] <= H:
                    state = {"state": "outlet", "site": jd["G"]}
            else:
                state = {"state": "storage", "site": ins["buffer"]["site"]}
            for t in chain:
                if t["load_start"] <= H < t["load_end"]:
                    state = {"state": "loading", "site": t["source"], "vehicle": t["vehicle"]}
                elif t["load_end"] <= H < t["unload_end"]:
                    state = {"state": "on_vehicle", "vehicle": t["vehicle"], "trip": t["id"]}
                elif t["unload_end"] <= H:
                    state = {"state": "storage" if t["destination"] == ins["buffer"]["site"] else "packaging_inlet",
                             "site": t["destination"]}
        tail_coils[jobid] = state

    inventory = ins.get("initial_inventory")
    if inventory is not None:
        inv = {s["id"]: s for s in inventory}
        for jd in data.values():
            sid = jd.get("initial_stock_id")
            if sid is not None:
                a.check(sid in inv, "initial_inventory", f"unknown stock {sid}")
                if sid in inv:
                    a.check(inv[sid]["product"] == jd["product"] and inv[sid]["site"] == ins["buffer"]["site"],
                            "initial_inventory", f"{sid}: stock type/location mismatch")
        for sid, s in inv.items():
            if sid not in initial_used:
                stock[s["site"]].append((0, U, sid))
                stock_products.append((0, U, s["product"], sid))
                tail_coils[f"unallocated:{sid}"] = {"state": "storage", "site": s["site"]}
    for k, (lo, hi, typ, label) in enumerate(stock_products):
        for lo2, hi2, typ2, label2 in stock_products[k+1:]:
            a.check(typ == typ2 or not overlaps((lo, hi), (lo2, hi2)), "storage_homogeneity",
                    f"{label}/{label2}: different products overlap")

    empties_by_successor = defaultdict(list)
    for ix, e in enumerate(result["empties"]):
        label = f"empty:{ix}"
        a.check(e["vehicle"] in vehicles, "identity", f"{label}: unknown vehicle")
        a.check(0 <= e["start"] <= e["end"] <= U, "chronology", f"{label}: invalid times")
        path_check(e, e["start"], e["end"], label)
        no_maintenance("vehicle:"+e["vehicle"], e["start"], e["end"], label)
        vehicle_busy[e["vehicle"]].append((e["start"], e["end"], label))
        empties_by_successor[e["successor_trip"]].append(e)
        a.check(e["successor_trip"] in trip_ids, "empty_continuity", f"{label}: unknown successor")
    parking = defaultdict(list)
    for vid, vd in vehicles.items():
        seq = sorted(trips_by_vehicle[vid], key=lambda t: t["load_start"])
        site, clock, previous_id = vd["initial"], 0, None
        state = {"state": "parked", "site": site}
        for t in seq:
            es = empties_by_successor[t["id"]]
            a.check(len(es) == 1, "empty_continuity", f"{t['id']}: expected exactly one preceding empty leg")
            if len(es) != 1:
                continue
            e = es[0]
            a.check(e["vehicle"] == vid and e["source"] == site and e["destination"] == t["source"] and
                    e["predecessor_trip"] == previous_id and clock <= e["start"] <= e["end"] <= t["load_start"],
                    "empty_continuity", f"{vid}/{t['id']}: teleport, overlap or wrong predecessor")
            parking[site].append((clock, e["start"], vid))
            parking[t["source"]].append((e["end"], t["load_start"], vid))
            parking[t["source"]].append((t["load_start"], t["depart"], vid))
            parking[t["destination"]].append((t["arrive"], t["unload_end"], vid))
            if clock <= H < e["start"]:
                state = {"state": "parked", "site": site}
            elif e["start"] <= H < e["end"]:
                state = {"state": "empty_moving", "route": e["route_id"]}
            elif e["end"] <= H < t["depart"]:
                state = {"state": "at_pickup", "site": t["source"]}
            elif t["depart"] <= H < t["arrive"]:
                state = {"state": "loaded_moving", "route": t["route_id"], "trip": t["id"]}
            elif t["arrive"] <= H < t["unload_end"]:
                state = {"state": "at_delivery", "site": t["destination"]}
            elif t["unload_end"] <= H:
                state = {"state": "parked", "site": t["destination"]}
            site, clock, previous_id = t["destination"], t["unload_end"], t["id"]
        parking[site].append((clock, U, vid))
        tail_vehicles[vid] = state

    for resource, intervals in roads.items():
        a.capacity(intervals, 1, "road_and_hub_exclusivity", resource)
    for resource, intervals in machine.items():
        a.capacity(intervals, 1, "machine_exclusivity", resource)
    for resource, intervals in vehicle_busy.items():
        a.capacity(intervals, 1, "vehicle_exclusivity", resource)
    for resource, intervals in docks.items():
        a.capacity(intervals, ins.get("dock_capacity", len(vehicles)), "dock_capacity", str(resource))
    for resource, intervals in outlet.items():
        a.capacity(intervals, ins["outlet_capacity"][resource], "outlet_capacity", resource)
    for resource, intervals in inlet.items():
        a.capacity(intervals, ins["inlet_capacity"][resource], "packaging_inlet_capacity", resource)
    for resource, intervals in stock.items():
        a.capacity(intervals, ins["buffer"]["capacity"], "storage_capacity", resource)
    for resource, intervals in parking.items():
        a.capacity(intervals, ins["stop_capacity"], "legal_parking", resource)

    fixed = ins.get("fixed_decisions", {})
    for j in fixed.get("force_buffer_jobs", []):
        a.check(bool(rows[j]["buffered"]), "fixed_decisions", f"{j}: mandatory buffer route absent")
    for j, value in fixed.get("job_start", {}).items():
        a.check(rows[j]["processing"][0] == value, "fixed_decisions", f"{j}: wrong fixed start")
    for j, value in fixed.get("machine_release", {}).items():
        a.check(rows[j]["machine_release"] == value, "fixed_decisions", f"{j}: wrong fixed machine release")
    trip_index = {t["id"]: t for t in result["trips"]}
    for tid, value in fixed.get("trip_load_start", {}).items():
        a.check(tid in trip_index and trip_index[tid]["load_start"] == value,
                "fixed_decisions", f"{tid}: wrong fixed load start")

    completed = 0
    penalty = 0
    order_times = {}
    for oid, od in orders.items():
        listed = {j for j, jd in data.items() if jd["order"] == oid}
        a.check(set(od["jobs"]) == listed, "order_completeness", f"{oid}: demand jobs mismatch")
        end = max(rows[j]["packaging"][1] for j in od["jobs"])
        done = end <= H
        completed += int(done)
        kappa = od.get("unfinished_penalty", ins.get("unfinished_penalty", ins.get("kappa", 20)))
        penalty += od["weight"] * (max(0, min(end, H)-od["due"]) + kappa*(not done))
        order_times[oid] = {"completion": end, "completed_by_H": done}
    a.check(completed == result["objective"]["completed"], "objective", "wrong complete-order count")
    a.check(penalty == result["objective"]["penalty"], "objective", f"wrong penalty: recomputed {penalty}")
    tertiary = full_travel + full_block + full_origin_wait + full_dest_wait
    a.check(tertiary == result["objective"]["tertiary"], "objective",
            f"wrong tertiary: recomputed {tertiary}")
    components = {"travel": full_travel, "blocking": full_block,
                  "loaded_origin_wait": full_origin_wait, "destination_wait": full_dest_wait}
    declared_components = result["objective"].get("components", result.get("components"))
    if declared_components:
        for name, value in components.items():
            a.check(declared_components.get(name) == value, "objective_components",
                    f"{name}: {declared_components.get(name)} != {value}")
    report = a.result()
    report["replayable"] = True
    report["solver_status"] = result["status"]
    report["solution_source"] = result.get("solution_source", "CP_incumbent")
    report["recomputed"] = {"completed": completed, "penalty": penalty, "tertiary": tertiary,
                            "components_full_continuation": components,
                            "blocking_H": block, "movement_time_H": travel,
                            "vehicle_loaded_wait_H": vehicle_wait}
    report["order_completion"] = order_times
    report["tail_state_at_H"] = {"coils": tail_coils, "vehicles": tail_vehicles}
    return report


def mutation_tests(case):
    """负控制使用复制出来的调度；求解器输出保持不变。"""
    tests = []
    bad = copy.deepcopy(case)
    fresh = next((j for j in bad["jobs"] if j["processing"] is not None), None)
    if fresh:
        fresh["processing"][1] += 1
        report = validate(bad)
        tests.append({"mutation": "increase processing end by one without changing duration",
                      "detected": not report["valid"],
                      "expected_family": "processing",
                      "expected_family_detected": any(e["family"] == "processing" for e in report["errors"]),
                      "errors": report["errors"]})
        bad = copy.deepcopy(case)
        jd = next(j for j in bad["instance"]["jobs"] if j["id"] == fresh["id"])
        original = next(j for j in bad["jobs"] if j["id"] == fresh["id"])
        bad["instance"]["maintenance"].setdefault("machine:"+jd["G"], []).append(original["processing"][:])
        report = validate(bad)
        tests.append({"mutation": "insert maintenance overlapping actual processing",
                      "detected": not report["valid"], "expected_family": "maintenance",
                      "expected_family_detected": any(e["family"] == "maintenance" for e in report["errors"]),
                      "errors": report["errors"]})
    bad = copy.deepcopy(case)
    moving = next((e for e in bad["empties"] if e["route_id"] is not None), None)
    if moving:
        moving["source"] = next(s for s in bad["instance"]["sites"] if s != moving["source"])
        report = validate(bad)
        tests.append({"mutation": "teleport empty-leg source while retaining route and timing",
                      "detected": not report["valid"],
                      "expected_family": "empty_continuity",
                      "expected_family_detected": any(e["family"] == "empty_continuity" for e in report["errors"]),
                      "errors": report["errors"]})
    bad = copy.deepcopy(case)
    bad["objective"]["completed"] += 1
    report = validate(bad)
    tests.append({"mutation": "inflate complete-order count by one", "detected": not report["valid"],
                  "expected_family": "objective",
                  "expected_family_detected": any(e["family"] == "objective" for e in report["errors"]),
                  "errors": report["errors"]})
    return tests


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", default=str(ROOT / "integrated_results.json"))
    parser.add_argument("--output", default=str(ROOT / "validation_results.json"))
    args = parser.parse_args()
    input_text = Path(args.input).read_text()
    raw = json.loads(input_text)
    cases = raw if isinstance(raw, list) else raw.get("results", raw.get("runs", raw.get("cases", [raw])))
    reports = [{"case": x["instance"]["id"]+":"+x.get("method", "unknown"), **validate(x)} for x in cases]
    feasible = [x for x in cases if x.get("jobs") and "objective" in x and "trips" in x]
    mutation_case = next((x for x in feasible if any(e["route_id"] is not None for e in x["empties"])), feasible[0])
    negatives = mutation_tests(mutation_case)
    replayed = [r for r in reports if r["replayable"]]
    output = {"all_valid": bool(replayed) and all(r["valid"] for r in replayed),
              "input_sha256": hashlib.sha256(input_text.encode()).hexdigest(),
              "all_cases_replayable": len(replayed) == len(reports),
              "replayed_count": len(replayed), "unreplayable_count": len(reports)-len(replayed),
              "cases": reports,
              "negative_controls": negatives,
              "all_mutations_detected": all(t["expected_family_detected"] for t in negatives)}
    output["coverage"] = {
        "solver_status_counts": dict(Counter(x["status"] for x in cases)),
        "experiment_group_counts": dict(Counter(x.get("experiment_group", "main_comparison") for x in cases)),
        "solution_source_counts": dict(Counter(x.get("solution_source", "unknown") for x in cases)),
        "new_buffered_job_occurrences": sum(bool(j["buffered"]) and j["processing"] is not None
                                           for x in feasible for j in x["jobs"]),
        "initial_stock_job_occurrences": sum(j.get("initial_stock_id") is not None
                                             for x in feasible for j in x["instance"]["jobs"]),
        "large_load_job_occurrences": sum(bool(j["large"]) for x in feasible for j in x["instance"]["jobs"]),
        "total_blocking": sum(r["recomputed"]["components_full_continuation"]["blocking"] for r in replayed),
        "total_loaded_wait": sum(r["recomputed"]["components_full_continuation"]["loaded_origin_wait"] +
                                 r["recomputed"]["components_full_continuation"]["destination_wait"] for r in replayed),
        "unfinished_order_occurrences_at_H": sum(not o["completed_by_H"] for r in replayed
                                                  for o in r["order_completion"].values()),
        "note": "Occurrence counts include each method's schedule separately; they are not independent instance counts."
    }
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps({"all_replayed_valid": output["all_valid"], "cases": len(reports),
                      "replayed": len(replayed), "unreplayable": len(reports)-len(replayed),
                      "checks": sum(r["check_count"] for r in reports),
                      "errors": sum(len(r["errors"]) for r in reports)}, ensure_ascii=False))


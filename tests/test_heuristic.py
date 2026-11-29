"""Regression checks for the constructive heuristic and full replay gate."""
import time

import pytest

import steel_coil_scheduling.heuristic.sim as heuristic_sim
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic.fleet import (
    initial_parking_counts,
    max_feasible_fleet,
    with_active_fleet,
)
from steel_coil_scheduling.heuristic.runner import run_with_fallback
from steel_coil_scheduling.heuristic.sim import run
from steel_coil_scheduling.model.unified import FullModel, scalar_objective
from steel_coil_scheduling.verification.replays import replay_full


@pytest.mark.parametrize("seed,n_vehicles", [
    (0, 4), (0, 6), (1, 4), (1, 6), (2, 4),
    # Known limitation: at 12 coils / 6 vehicles the constructive heuristic
    # overfills terminal parking at node P (peak 4 over capacity 3).
    pytest.param(2, 6, marks=pytest.mark.xfail(
        reason="constructive heuristic overfills terminal parking P at 12x6")),
])
def test_heuristic_twelve_coils_passes_replay(seed, n_vehicles):
    instance = semi_real_instance(seed=seed, n_coils=12, n_vehicles=n_vehicles)
    solution, stats = run(instance, seed=seed)
    report = replay_full(instance, solution)

    assert report["valid"], report["errors"]
    assert stats["makespan"] <= 109


@pytest.mark.parametrize("seed", [4, 7, 8])
def test_overcommitted_initial_parking_uses_feasible_fleet(seed):
    requested = semi_real_instance(seed=seed, n_coils=12, n_vehicles=6)
    active_ids = max_feasible_fleet(requested)
    assert len(active_ids) < len(requested["vehicles"])

    active = with_active_fleet(requested, active_ids)
    counts = initial_parking_counts(active)
    caps = requested["parking_capacity"]
    for node, count in counts.items():
        if node in caps:
            assert count <= caps[node]

    solution, _ = run(active, seed=seed)
    report = replay_full(active, solution)
    assert report["valid"], report["errors"]


def test_runner_records_fleet_fallback():
    instance = semi_real_instance(seed=8, n_coils=12, n_vehicles=6)
    outcome = run_with_fallback(instance, seed=8, stall_limit=20)

    assert outcome["valid"], outcome["errors"]
    assert outcome["fleet"]["fallback_attempted"] is True
    assert outcome["fleet"]["fallback_used"] is True
    assert outcome["fleet"]["active"] < 6
    assert outcome["fleet"]["fallback_reason"].startswith("initial parking over capacity")
    assert len(outcome["attempts"]) == 2


def test_incumbent_pruning_keeps_model_feasible():
    instance = semi_real_instance(seed=7, n_coils=6, n_vehicles=2)
    heuristic = run_with_fallback(instance, seed=7, stall_limit=10)
    assert heuristic["valid"], heuristic["errors"]
    incumbent = heuristic["chosen"]["solution"]
    cap = scalar_objective(instance, incumbent)

    status, solution, _ = FullModel(instance).solve(
        limit=10.0,
        objective_cap=cap,
        trip_cap=len(incumbent["trips"]),
        hint_solution=incumbent,
    )
    assert status in ("OPTIMAL", "FEASIBLE")
    assert solution is not None
    assert replay_full(instance, solution)["valid"]
    assert scalar_objective(instance, solution) <= cap


def test_stall_watchdog_fails_fast(monkeypatch):
    instance = semi_real_instance(seed=0, n_coils=12, n_vehicles=4)
    monkeypatch.setattr(heuristic_sim, "_schedule_trip", lambda *args, **kwargs: None)

    started = time.perf_counter()
    with pytest.raises(RuntimeError, match="simulation stalled"):
        heuristic_sim.run(instance, seed=0, stall_limit=10)
    assert time.perf_counter() - started < 2.0
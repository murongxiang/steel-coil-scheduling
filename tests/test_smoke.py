"""Minimal import/smoke checks; not a substitute for the full closure gates."""
from steel_coil_scheduling.data.examples import full_instance
from steel_coil_scheduling.model.unified import FullModel, scalar_objective
from steel_coil_scheduling.verification.replays import replay_full


def test_unified_smoke():
    inst = full_instance()
    status, sol, _ = FullModel(inst).solve(limit=10.0)
    assert status in ("OPTIMAL", "FEASIBLE")
    assert sol is not None
    assert replay_full(inst, sol)["valid"]
    assert scalar_objective(inst, sol) == sol["scalar"]

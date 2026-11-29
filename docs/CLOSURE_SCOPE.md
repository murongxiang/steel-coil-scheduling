# CLOSURE_SCOPE: the finite class X of model closure (fixed boundary)

This document is the sole source of the closure criteria. Closure means: on the
finite class X defined below, every constraint family C1–C13 is a hard
constraint of `FullModel`, the independent replay checker rejects schedules
that violate any of them, the causal third tier enters the objective, and the
verification ledger reports no non-green status within the class. **Closure
does not require real plant data, does not require solving 40×6, and does not
require performance conclusions.**

## 1. Time and interval semantics

- Time is a non-negative integer scale. In the reference implementation one
  tick = 5 minutes; the tick is an abstract integer, and the unit affects
  magnitudes only, not structure.
- Every occupancy is a half-open interval $[s, e)$: activities sharing an
  endpoint are compatible (an unload ending at $e$ does not conflict with the
  next occupancy starting at $s = e$).
- Evaluation horizon $H$ and continuation horizon $\mathcal{T} \ge H$: order
  completion is evaluated truncated to $[0, H]$ (C13); vehicle and resource
  timelines extend to $\mathcal{T}$.
- Loading takes a fixed 1 tick and unloading a fixed 1 tick (finite action
  atoms); buffering and parking are variable-length intervals.

## 2. Finite route-template set Π

Under the reference topology, Π consists of three route templates (each with
the headway trajectory, conflict-zone occupancy, and duration):

| Template | Path | Duration | Conflict zone |
|---|---|---|---|
| G→P | edge:G>X(4) → hub:X(1) → edge:X>P(3) | 8 | hub:X |
| B→P | edge:B>X(3) → hub:X(1) → edge:X>P(2) | 6 | hub:X |
| G→B | edge:G>X(4) → hub:X(1) → edge:X>B(2) | 7 | hub:X |

The empty-move template set is the reversal / endpoint combination of the same
three templates (`_route2(src, dst)` enumerates the finite endpoint pairs) and
enters Π. **Topology declaration: a single shared hub (hub:X). Every loaded
and empty leg passes hub:X, so hub exclusivity is downstream-merge exclusivity.
Π contains no parallel-lane pairs; lane changes do not exist inside X.**
Multi-lane yards or post-hub merging require extending Π and reopening the
corresponding sub-items of C11; those lie outside class X.

## 3. Finite 2D loading catalog Λ_v

- The deck is a rectangular integer grid of `deck_width × deck_length`.
- Orientation set Ω = {0°, 90°, 180°, 270°, 45°} (finite).
- Placement coordinates are the lower-left corner of the rotated footprint's
  axis-aligned bounding box, on a unit grid step.
- Λ_v is enumerated over the full finite domain (AABB grid × Ω) by
  `catalog_gen.generate`; every candidate is certified by
  `layout_certificate` (containment, SAT non-overlap, mixing compatibility,
  center of gravity), and only VALID candidates enter the catalog. Candidates
  inside the numerical margin are marked UNVERIFIED and excluded.
  `completeness_proof` establishes that the catalog is sound and complete over
  the declared domain.
- **Placements outside the catalog are outside X.** Support and lashing, under
  the flat-deck assumption, reduce to "inside the boundary with the footprint
  resting on the deck"; non-flat decks (saddles) are outside X.

## 4. Fields and units

`schema_full.read_full_schema` checks the following fields one by one; a
missing field yields NOT_ASSESSED, never a silent default:

- Coils: product, spec, surface, mass, width, length, height,
  center_of_gravity, mixing_class, order.
- Vehicles: initial, max_load, deck_width, deck_length, body_length,
  vehicle_width, turn_capability, safe_gap, speed_factor.
- Roads: source, destination, duration, lane_width, clearance, length,
  conflict_zones, turn_radius, allowed_envelope.
- Machines: processing_time (per machine), the changeover matrix,
  initial_product.
- Stock: unique id, product/spec/surface (three-way compatibility), site.
- Capacities: parking / dock / outlet / inlet / buffer / reception (capacity
  and unit conventions: coil counts by default; reception_time explicit).
- Maintenance: three calendars — machine (machine:id), vehicle (vehicle:id),
  road (road_maintenance) — resource × interval.
- Orders: release, due, weight, kappa (per order), multi-coil jobs.

## 5. Data provenance

- `schema_full.semi_real_instance` is a **synthetic generator**: magnitudes
  follow published steel-coil logistics practice (coil mass 8–25 t, width
  0.8–1.6 m, 3 m × 12 m flatbed, one tick = 5 min), with complete fields and
  consistent units, marked `provenance: synthetic`.
- It does not impersonate real plant data. Real-data integration is separate
  work, carried out after closure.
- Legacy small examples (`full_instance`) that lack full-schema fields are
  reported by the ledger as NOT_ASSESSED, with no silent upgrade.

## 6. Instance tiers (closure criteria vs. performance boundary)

| Tier | Scale | Purpose |
|---|---|---|
| closure | 4–6 coils / 2–4 vehicles | Closure and all negative controls (must be all green) |
| throughput | 12×4 / 16×4 | End-to-end executability evidence (requires FEASIBLE + replay-valid) |
| scale-boundary | 40×6 | Recorded only as a search-budget boundary (`scale_run.json`); **not part of the closure criteria** |

> **Role of this document**: the source of the boundary criteria. "Done" here
> means: closed within the finite class X below. Real-plant deployment, 40×6
> solving, and performance optimality are future work, listed in §8.

## 7. Closure criteria (acceptance checklist)

All seven must hold simultaneously; missing any one means no closure:

1. Every family C1–C13 has a hard CP constraint in `FullModel`.
2. Every family has an independent replay token and a negative control in
   which a violating schedule is rejected by replay.
3. The causal third tier $\widetilde{U}_3 = \alpha W_{\mathrm{traffic}} +
   \beta W_{\mathrm{dock}} + \gamma B_{\mathrm{machine}} + \delta T_{\mathrm{move}}$
   enters the objective, each layer clamped to $[0, H]$, with no free residual.
4. `FullModel_verification.all_pass = true`, with no hardcoded True.
5. `ledger_audit` passes (token, execution, and negative-control views).
6. The ledger reports only VALID within the class; the sole permitted REDUCED
   entry is the declared out-of-class full-column equivalence premise.
7. Λ_v is sound and complete over the declared domain.

**In plain terms**: every constraint family must come as a triple — a hard
constraint in the model, an independent check in replay, and a negative control
that deliberately violates it. `all_pass` must not be a hardcoded True; the
ledger must show VALID everywhere except the single declared out-of-class
premise.

## 8. Future work outside class X

The following items lie outside class X and proceed under their own
preconditions:

- Real-plant data integration (separate post-closure work, cf. §5);
- 40×6 solving and performance / optimality conclusions (currently recorded as
  a search-budget boundary);
- Learning-based online dispatching policies;
- Multi-lane yards, lane changes, and post-hub merging (extend Π and reopen
  the corresponding C11 sub-items when undertaken);
- Non-flat-deck support / lashing certificates;
- Continuous time (class X is integer-time).

> When admitting an item, first extend Π and reopen the corresponding
> sub-items, then update the closure criteria.
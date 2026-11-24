# Minimal input templates

Only model-facing fields are kept. Display-only fields (customer address,
certificate, production date, driver, geometry descriptions, etc.) were removed.

| File | Grain | Columns |
|---|---|---|
| `coil_master_template.csv` | coil | coil_no, grade, spec, surface, mass, width, length, height, order |
| `order_template.csv` | order | id, release, due, weight, kappa, jobs |
| `vehicle_template.csv` | vehicle | id, initial, max_load, deck_width, deck_length, body_length, vehicle_width, turn_capability, safe_gap, speed_factor |
| `route_template.csv` | route | id, source, destination, duration, lane_width, clearance, length, turn_radius, allowed_envelope, conflict_zones |
| `stock_template.csv` | stock coil | id, product, spec, surface, site |

`release`, `due`, `processing_by_machine`, `packaging_by_packager` remain because
the solver needs them; all other dates/descriptive fields were deleted.

The executable contract is `src/steel_coil_scheduling/data/contract.py`
(`FULL_FIELDS`).

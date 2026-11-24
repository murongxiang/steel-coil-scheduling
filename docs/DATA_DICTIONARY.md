# Data dictionary (minimal)

## Coil
`coil_no`, `grade`, `spec`, `surface`, `mass`, `width`, `length`, `height`, `order`.

Solver-only fields remain in the instance: `product`, `mixing_class`,
`center_of_gravity`, `eligible_machines`, `processing_by_machine`,
`eligible_packagers`, `packaging_by_packager`, `initial_stock_id`.

## Order
`id`, `release`, `due`, `weight`, `kappa`, `jobs`.

## Vehicle
`id`, `initial`, `max_load`, `deck_width`, `deck_length`, `body_length`,
`vehicle_width`, `turn_capability`, `safe_gap`, `speed_factor`.

## Route
`id`, `source`, `destination`, `duration`, `lane_width`, `clearance`, `length`,
`turn_radius`, `allowed_envelope`, `conflict_zones`, `path`.

## Stock
`id`, `product`, `spec`, `surface`, `site`.

All date/document/address/driver/certificate fields were removed. Only
`release` and `due` remain because they are part of the scheduling model.

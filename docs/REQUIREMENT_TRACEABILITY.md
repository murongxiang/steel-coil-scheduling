# Requirement-to-Constraint Traceability

This matrix maps each requirement of the original problem to the mathematical
specification that encodes it in the unified constraint formulation. Status
describes the checked sub-problem only; "present in the specification" is not
the same as "enforced by an executable constraint". The closure state of every
family C1–C13 — hard constraint in `FullModel`, independent replay check, and
a rejecting negative control — is defined and audited in
[CLOSURE_SCOPE.md](CLOSURE_SCOPE.md) §7 and is not repeated per row here.

| Requirement | Specification |
|---|---|
| An order completes only when all its coils are packaged | C13, $C_o=\max_j C_j$ over the order's coils |
| Arrivals and unforeseeable future | C1/C13 with the frozen boundary |
| Penalty for uncompleted orders | Truncated completion time + incompletion penalty (tiers $U_1$, $U_2$) |
| Eligible machine sets | Assignment variables with eligibility relations |
| Product changeovers | C3, explicit changeover activity, sequence-dependent |
| Unique initial stock | C1/C5 |
| Initial stock is never re-produced | Source selection is mutually exclusive with processing |
| Optional staging between production and packaging | C2/C5 |
| Staging is homogeneous and capacitated | Interval capacity with product-mixing exclusivity |
| Finite machine outlets and post-processing occupancy | $E/F$ separation with outlet occupancy |
| Packaging inlets admit arrivals | C6 |
| Payload limit | C7 |
| Multi-coil 2D deck layout | Feasible loading patterns $\Lambda_v$ with layout certificates |
| Mixed-load compatibility | C7, pattern inputs |
| Heterogeneous vehicles / speed / size | Pattern and vehicle selection |
| Empty moves and true positions | C8 |
| Legal parking with finite slots | C9 |
| Multiple paths over a 2D network | C10, finite route templates $\Pi$ |
| Directional lanes | Directed templates over the road graph |
| Body fully clears a segment | C11/C12 |
| Safe following, no overtaking | C11, trajectory constraints |
| Junction conflicts and compatible parallelism | C11, conflict zones |
| No stopping at illegal points | C10, contiguous occupancy |
| Planned maintenance | C12, full-interval avoidance |
| Dynamic freezing and commitments | C13 |
| Evaluation horizon $H$ and continuation $\mathcal{T}$ | Time-boundary specification |
| Third-tier operational cost | Within-$H$ waiting / blocking / travel time, causally attributed |
| Coil queueing time | Occupancy = pure queueing + service identity |
| Online value labels | Future work (non-anticipative value), outside class X |
| Strong-lookahead baselines | Same budget, same information |
| Training/deployment use one selector | Shared function with permutation invariance |
| Experimental statistics and generalization | Independent repeats, fixed protocol |

Items that remain outside the current modeling scope (oblique rotations beyond
the witness orientation, exact continuous turning sweeps, general-scale catalog
completeness proofs, and online policies) are listed in
[CLOSURE_SCOPE.md](CLOSURE_SCOPE.md) §8; they cannot be closed by adding more
instances of the same simplified kind. A full-schema check must return
NOT_ASSESSED for unknown fields rather than silently assuming them.
# Figure caption (English submission)

**Figure X.** Integrated steel-coil scheduling Gantt chart for the illustrative
six-coil, two-vehicle instance. Rows are processing machines (GA, GB), packaging
machines (PA, PB), and vehicles (V0, V1), separated into three resource groups.
Each colour represents a distinct coil, and the number on each bar indicates the
coil index; vehicle bars reuse the colour of the carried coil. Dashed light-grey
bars denote empty vehicle moves (E), dark-grey bars denote mixed-load trips
(labelled T#), and orange hatching denotes maintenance windows. The horizontal
axis is wall-clock time in hours; the makespan is reported in the subtitle. The
chart shows the coupled material, machine, packaging, and transport schedule,
including non-trivial empty repositioning and maintenance avoidance.

Suggested in-text sentence:

> Figure X presents the integrated schedule as a resource–time Gantt chart;
> product colours expose changeovers, while empty moves and maintenance windows
> are shown explicitly rather than hidden in the resource rows.

## Rendering

```bash
python3 scripts/run_gantt.py 6 2 30
python3 scripts/render_gantt.py
```

Outputs: `artifacts/reports/gantt.png` (300 dpi) and
`artifacts/reports/gantt.pdf` (vector).

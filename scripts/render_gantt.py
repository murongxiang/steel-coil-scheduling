"""Re-render the saved solution without re-solving."""
import json
from pathlib import Path
from _bootstrap import *  # noqa: F401,F403
from steel_coil_scheduling.experiments.gantt import render_gantt

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "artifacts" / "runs" / "gantt_solution.json"
out = ROOT / "artifacts" / "reports" / "gantt.png"
data = json.loads(src.read_text())
inst = data["instance"]
title = 'Steel-coil scheduling Gantt chart'
print(render_gantt(inst, data["solution"], out, title=title))

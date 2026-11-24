"""车间调度甘特图：机器加工/包装、车辆载货/空驶与检修窗口。

版式取经典 JSP 论文甘特图样式：资源分行、每个工件（卷）一种独立颜色、
条上只标工件号、浅色虚线网格，不堆叠行底色/斜纹/分段渐变等装饰。

* 加工与包装泳道按机器分行；车辆泳道按车分行，三组之间留缝；
* 条块按卷号着色（tab20 循环），标签为卷的数字编号；
* 空驶为浅灰虚线块标 ``E``；混装为深灰标车次；检修窗口为浅橙底纹；
* 横轴为小时；副标题行报告 coils/vehicles/trips 与 makespan。

对任意 ``FullModel`` 的解（``instance`` + ``sol``）都可渲染。
"""
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from ..data.generator import semi_real_instance
from ..geometry.motion import reposition_cost
from ..model.unified import FullModel
from ..paths import REPORTS_DIR, RUNS_DIR

# 论文/报告统一字体：英文 Times New Roman，中文 SimSun/苹方回退。
plt.rcParams.update({
    'font.family': ['Times New Roman', 'Arial Unicode MS',
                    'Heiti TC', 'Songti SC'],
    'font.size': 9,
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8,
    'axes.unicode_minus': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.formatter.useoffset': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 300,
})

MINUTES_PER_TICK = 5
TICKS_PER_HOUR = 60 / MINUTES_PER_TICK

EMPTY_FACE, EMPTY_EDGE = '#EAEAEA', '#9A9A9A'
MIXED_COLOR = '#8A8A8A'
MAINT_COLOR = '#E69F00'
INK = '#252525'
GRID = '#C9C9C9'

# Qualitative job palette: IBM Carbon categorical (14) + Paul Tol muted
# extension — curated for maximum contrast between neighbouring categories.
JOB_PALETTE = [
    '#6929C4', '#1192E8', '#005D5D', '#9F1853', '#FA4D56',
    '#198038', '#002D9C', '#EE538B', '#B28600', '#009D9A',
    '#570408', '#012749', '#8A3800', '#A56EFF', '#332288',
    '#44AA99', '#999933', '#DDCC77', '#882255', '#117733',
]

BAR_H = 0.72
GROUP_GAP = 0.35


def _job_key(jid):
    digits = ''.join(c for c in jid if c.isdigit())
    return (int(digits) if digits else 0, jid)


def _job_num(jid):
    return ''.join(c for c in jid if c.isdigit()) or jid


def _textcolor(face):
    """Dark text on light fills, white on dark fills."""
    r, g, b = mcolors.to_rgb(face)
    return INK if 0.299 * r + 0.587 * g + 0.114 * b > 0.58 else 'white'


def _collect(instance, sol):
    """Return machine/vehicle swimlanes of bar dicts."""
    init = instance.get('machine_initial_product', {})
    galv = {m: [] for m in sorted(k for k in init if k.startswith('G'))}
    pack = {m: [] for m in sorted(k for k in init if k.startswith('P'))}
    veh = {v['id']: [] for v in instance['vehicles']}

    for jid, rec in sol['jobs'].items():
        if rec.get('processing') is not None:
            s, e = rec['processing']
            galv.setdefault(rec['proc_machine'], []).append(
                dict(s=s, e=e, label=jid, product=rec['product'],
                     kind='process'))
        ps, pe = rec['packaging']
        pack.setdefault(rec['pack_machine'], []).append(
            dict(s=ps, e=pe, label=jid, product=rec['product'],
                 kind='package'))

    trips_by_veh = defaultdict(list)
    for t in sol['trips']:
        trips_by_veh[t['vehicle']].append(t)
    vinit = {v['id']: v['initial'] for v in instance['vehicles']}
    for vid, ts in trips_by_veh.items():
        ts.sort(key=lambda t: t['load'])
        pos, prev_ue = vinit[vid], 0
        for t in ts:
            if pos != t['origin']:
                d = reposition_cost(pos, t['origin'])
                veh[vid].append(dict(
                    s=prev_ue, e=prev_ue + d,
                    label=f'Empty {pos}→{t["origin"]}', product=None,
                    kind='empty'))
            products = {sol['jobs'][c]['product'] for c in t['coils']}
            veh[vid].append(dict(
                s=t['load'], e=t['unload_end'], label=f'T{t["id"]}',
                product=next(iter(products)) if len(products) == 1 else None,
                kind='loaded' if len(t['coils']) == 1 else 'mixed',
                coils=t['coils']))
            pos, prev_ue = t['dest'], t['unload_end']
    return galv, pack, veh


def _maint_windows(instance):
    by_lane = defaultdict(list)
    for key, windows in instance.get('maintenance', {}).items():
        lane = key.split(':', 1)[1] if ':' in key else key
        by_lane[lane].extend((a, b) for a, b in windows)
    for vid, windows in instance.get('vehicle_maintenance', {}).items():
        by_lane[vid].extend((a, b) for a, b in windows)
    return by_lane


def render_gantt(instance, sol, out_png=None, title='', narrow_labels=False):
    """Render the schedule as a compact, publication-style Gantt chart."""
    galv, pack, veh = _collect(instance, sol)
    maint = _maint_windows(instance)

    groups = [('Processing', galv), ('Packaging', pack), ('Vehicles', veh)]

    # Row assignment with a gap between groups.
    rows, group_spans = [], []
    y = 0.0
    for gname, group in groups:
        start = y
        for name in sorted(group):
            rows.append({'y': y, 'name': name, 'group': gname,
                         'bars': group[name]})
            y += 1.0
        group_spans.append((gname, start - 0.5, y - 0.5))
        y += GROUP_GAP

    n_rows = len(rows)
    max_end = 0.0
    for r in rows:
        for b in r['bars']:
            max_end = max(max_end, b['e'])
    if not max_end:
        max_end = instance.get('H', 240)
    cmax_h = max_end / TICKS_PER_HOUR
    # Do not draw the empty 20 h horizon.  Fit the observed makespan with margin.
    xmax = max(1.0, math.ceil(cmax_h + 0.65))

    # One colour per coil (classic JSP style); vehicle bars reuse it.
    job_ids = sorted(sol.get('jobs', {}), key=_job_key)
    job_color = {jid: JOB_PALETTE[i % len(JOB_PALETTE)]
                 for i, jid in enumerate(job_ids)}
    job_num = {jid: _job_num(jid) for jid in job_ids}

    # Operation index per coil = chronological rank of every event it touches
    # (processing, packaging, and each trip it rides), so J-O labels always
    # increase left-to-right along that coil's route.
    events = defaultdict(list)
    for jid, rec in sol.get('jobs', {}).items():
        if rec.get('processing') is not None:
            events[jid].append(tuple(rec['processing']))
        if rec.get('packaging') is not None:
            events[jid].append(tuple(rec['packaging']))
    for t in sol.get('trips', []):
        for c in t['coils']:
            events[c].append((t['load'], t['unload_end']))
    op_rank = {jid: {se: i + 1 for i, se in
                     enumerate(sorted(set(ev)))}
               for jid, ev in events.items()}

    def op_label(jid, s, e):
        return f'{job_num[jid]}-{op_rank[jid].get((s, e), "?")}'

    fig_h = max(2.8, 0.46 * n_rows + 1.5)
    fig_w = 8.6 if n_rows <= 10 else 9.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.16)

    def add_bar(y0, s, e, face, label='', *, edge='#333333', hatch=None,
                tcolor=None, alpha=1.0, h=BAR_H, lw=0.6, z=3, ls='-',
                min_w=0.3, short=None):
        left, w = s / TICKS_PER_HOUR, max(e - s, 0.03) / TICKS_PER_HOUR
        ax.barh(y0, w, left=left, height=h, color=face, edgecolor=edge,
                linewidth=lw, hatch=hatch, alpha=alpha, zorder=z,
                linestyle=ls)
        shown = label if w >= min_w else (short or '') if w >= 0.14 else ''
        if shown:
            ax.text(left + w / 2, y0, shown, ha='center', va='center',
                    fontsize=6.8, color=tcolor or _textcolor(face),
                    zorder=z + 2, clip_on=True)
        return left, w

    # Maintenance windows first (behind the task bars).
    for r in rows:
        for a, b in maint.get(r['name'], []):
            ax.barh(r['y'], max(b - a, 0.03) / TICKS_PER_HOUR,
                    left=a / TICKS_PER_HOUR, height=0.9, color=MAINT_COLOR,
                    alpha=0.18, edgecolor=MAINT_COLOR, hatch='///',
                    linewidth=0.6, zorder=1, align='center')

    for r in rows:
        for b in r['bars']:
            if b['e'] <= b['s']:
                continue
            if b['kind'] in ('process', 'package'):
                face = job_color.get(b['label'], '#9A9A9A')
                add_bar(r['y'], b['s'], b['e'], face,
                        op_label(b['label'], b['s'], b['e']),
                        short=job_num[b['label']])
            elif b['kind'] == 'empty':
                add_bar(r['y'], b['s'], b['e'], EMPTY_FACE, 'E',
                        edge=EMPTY_EDGE, ls=(0, (3, 2)),
                        tcolor='#5A5A5A', min_w=0.2)
            elif b['kind'] == 'mixed':
                add_bar(r['y'], b['s'], b['e'], MIXED_COLOR, b['label'],
                        tcolor='white')
            else:  # loaded trip: same colour as its coil
                coil = b['coils'][0]
                face = job_color.get(coil, '#9A9A9A')
                add_bar(r['y'], b['s'], b['e'], face,
                        op_label(coil, b['s'], b['e']),
                        short=job_num[coil])

    # Axes and labels: short lane names; group names live in the left margin.
    ax.set_yticks([r['y'] for r in rows])
    ax.set_yticklabels([r['name'] for r in rows])
    ax.set_ylim(y - 0.5 - GROUP_GAP / 2, -0.6)
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.set_xlabel('Time (h)')
    ax.set_ylabel('Resource')
    ax.grid(axis='x', which='major', color='#D8D8D8', linewidth=0.6,
            linestyle=(0, (4, 3)))
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', length=2.5, width=0.6, colors=INK)
    ax.spines['left'].set_color('#BDBDBD')
    ax.spines['bottom'].set_color('#BDBDBD')

    # Legend for the non-job bars only (coil colours need no legend).
    handles = [
        Patch(facecolor=EMPTY_FACE, edgecolor=EMPTY_EDGE,
              linestyle=(0, (3, 2)), label='Empty move (E)'),
        Patch(facecolor=MIXED_COLOR, edgecolor='#333333',
              label='Mixed-load trip (T#)'),
        Patch(facecolor=MAINT_COLOR, edgecolor=MAINT_COLOR,
              alpha=0.3, hatch='///', label='Maintenance'),
    ]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 0.97),
               ncol=len(handles), frameon=False, handlelength=1.8,
               columnspacing=1.3, handletextpad=0.5)

    out_png = Path(out_png) if out_png else REPORTS_DIR / 'gantt.png'
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches='tight', pad_inches=0.08)
    fig.savefig(out_png.with_suffix('.pdf'), bbox_inches='tight',
                pad_inches=0.08)
    plt.close(fig)
    return out_png


def save_solution(instance, sol, out_json=None):
    """Save instance + solution for re-rendering/audit."""
    out_json = Path(out_json) if out_json else RUNS_DIR / 'gantt_solution.json'
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {'instance': instance, 'solution': sol}
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    return out_json


def main():
    n_coils = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n_vehicles = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
    n_galv = int(sys.argv[4]) if len(sys.argv) > 4 else None
    n_pack = int(sys.argv[5]) if len(sys.argv) > 5 else None
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else (os.cpu_count() or 8)

    inst = semi_real_instance(seed=7, n_coils=n_coils, n_vehicles=n_vehicles,
                              n_galv=n_galv, n_pack=n_pack)
    lanes = {
        'galv': sum(1 for m in inst['machine_initial_product'] if m.startswith('G')),
        'pack': sum(1 for m in inst['machine_initial_product'] if m.startswith('P')),
        'vehicles': len(inst['vehicles'])}

    # 每次运行落一个带时间索引的子文件夹，互不覆盖。
    now = datetime.now()
    run_id = now.strftime('%Y%m%d_%H%M%S')
    run_dir = RUNS_DIR / run_id
    k = 1
    while run_dir.exists():
        run_dir = RUNS_DIR / f'{run_id}_{k}'
        k += 1
    run_dir.mkdir(parents=True)

    meta = {
        'run_id': run_id, 'timestamp': now.isoformat(timespec='seconds'),
        'params': {'n_coils': n_coils, 'n_vehicles': n_vehicles, 'budget': budget,
                   'n_galv': n_galv, 'n_pack': n_pack, 'workers': workers,
                   'warm_start': True, 'seed': 7},
        'status': None, 'lanes': lanes}

    t0 = time.time()
    status, sol, _ = FullModel(inst).solve(limit=budget, workers=workers,
                                           warm_start=True)
    meta['elapsed_s'] = round(time.time() - t0, 1)
    meta['status'] = status

    if sol is None:
        meta['error'] = 'no solution within budget'
        meta['scale'] = {'coils': len(inst['jobs']),
                         'vehicles': len(inst['vehicles'])}
        (run_dir / 'instance.json').write_text(
            json.dumps(inst, ensure_ascii=False, indent=2) + '\n')
        (run_dir / 'meta.json').write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return

    ends = [rec['packaging'][1] for rec in sol['jobs'].values()]
    ends += [t['unload_end'] for t in sol['trips']]
    makespan = max(ends) if ends else 0
    meta['completed'] = sol['completed']
    meta['makespan_ticks'] = makespan
    meta['makespan_hours'] = round(makespan / TICKS_PER_HOUR, 2)

    (run_dir / 'instance.json').write_text(
        json.dumps(inst, ensure_ascii=False, indent=2) + '\n')
    save_solution(inst, sol, run_dir / 'solution.json')
    out_png = render_gantt(inst, sol, out_png=run_dir / 'gantt.png',
                           narrow_labels=len(inst['jobs']) > 8,
                           title='Steel-coil scheduling Gantt chart')
    (run_dir / 'meta.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + '\n')

    # 同步一份「最新」预览到 reports/，方便 IDE 里直接看 gantt.png。
    for ext in ('.png', '.pdf'):
        src = out_png.with_suffix(ext)
        if src.exists():
            shutil.copy2(src, REPORTS_DIR / f'gantt{ext}')

    meta['png'] = str(out_png)
    meta['pdf'] = str(out_png.with_suffix('.pdf'))
    meta['latest_png'] = str(REPORTS_DIR / 'gantt.png')
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

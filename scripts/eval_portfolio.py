#!/usr/bin/env python3
"""Verified portfolio over existing component artifacts.

Two reporting modes, both honest about compute:
  oracle   : per-instance min over components (upper bound, budgets not matched)
  baseline : each component vs ALNS alone

Usage:
  python3 scripts/eval_portfolio.py \
      --component alns=artifacts/rl/alns_16x4_9seeds.json \
      --component mcts=artifacts/rl/mcts_alns_16x4_9seeds.json \
      --baseline-name alns
"""
import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401


def load_rows(path):
    d = json.loads(Path(path).read_text())
    return d.get('rows', d if isinstance(d, list) else [])


def index(rows):
    out = {}
    for r in rows:
        if r.get('valid') and r.get('objective') is not None:
            out[(r['case'], r['seed'])] = (r['objective'],
                                           r.get('makespan'))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--component', action='append', required=True,
                    help='name=path to artifact JSON with rows[{case,seed,objective}]')
    ap.add_argument('--baseline-name', default='alns')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    comps = {}
    for spec in args.component:
        name, _, path = spec.partition('=')
        comps[name] = index(load_rows(path))
    if args.baseline_name not in comps:
        print(f'baseline {args.baseline_name!r} not in components')
        return 2

    base = comps[args.baseline_name]
    all_keys = sorted(set().union(*[set(c) for c in comps.values()]))
    rows, wins, ties, losses, marg_gain, marg_loss = [], 0, 0, 0, [], []
    for key in all_keys:
        b = base.get(key)
        port = {n: v for n, v in ((n, c.get(key)) for n, c in comps.items())
                if v is not None}
        row = {'case': key[0], 'seed': key[1],
               'baseline': b[0] if b else None,
               'components': {n: v[0] for n, v in port.items()}}
        if b is None or not port:
            row['note'] = 'incomplete'
            rows.append(row)
            continue
        best_name, (best_obj, _) = min(port.items(), key=lambda kv: kv[1][0])
        row['portfolio_objective'] = best_obj
        row['portfolio_winner'] = best_name
        diff = b[0] - best_obj
        rel = diff / max(1.0, abs(b[0]))
        row['delta'] = diff
        row['delta_rel'] = round(rel, 4)
        if diff > 0:
            wins += 1
            marg_gain.append(rel)
        elif diff < 0:
            losses += 1
            marg_loss.append(rel)
        else:
            ties += 1
        rows.append(row)

    evaluated = wins + ties + losses
    summary = {'baseline': args.baseline_name,
               'instances': len(rows), 'evaluated': evaluated,
               'portfolio_wins': wins, 'ties': ties, 'losses': losses,
               'win_rate': wins / evaluated if evaluated else None,
               'never_worse': losses == 0,
               'mean_gain_when_winning': (sum(marg_gain) / len(marg_gain)
                                          if marg_gain else None),
               'worst_regression': min(marg_loss) if marg_loss else 0.0}
    print(json.dumps({'summary': summary, 'rows': rows},
                     ensure_ascii=False, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({'summary': summary, 'rows': rows},
                                  ensure_ascii=False, indent=2) + '\n')
        print(f'saved {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

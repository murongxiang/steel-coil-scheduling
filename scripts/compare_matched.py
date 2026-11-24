#!/usr/bin/env python3
"""Wall-clock-matched comparison: uniform-prior MCTS vs ALNS.

For every (case, seed) the ALNS anytime history is cut at the number of
seconds the MCTS run actually consumed on that seed, so the comparison is
paired on wall-clock, not on iteration count.  Also reports the fixed
8-iteration baseline and the {MCTS, ALNS} verified portfolio.

Usage:
    python scripts/compare_matched.py \
        --mcts artifacts/rl/mcts_alns_16x4_uniform_v2.json \
        --alns-anytime artifacts/rl/alns_anytime_240s.json \
        --alns-fixed artifacts/rl/alns_all_8iter_timed.json \
        --out artifacts/rl/compare_matched_16x4.json
"""

from __future__ import annotations

import argparse
import json
import math


def load_rows(path):
    d = json.load(open(path))
    return d['rows'] if isinstance(d, dict) else d


def alns_at_time(row, t):
    """Best ALNS objective reachable within t seconds (from anytime history)."""
    best = None
    for h in row.get('history', []):
        if h.get('elapsed', 0.0) <= t:
            o = h['objective']
            best = o if best is None else min(best, o)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mcts', action='append', required=True,
                   help='MCTS artifact(s); repeatable')
    p.add_argument('--alns-anytime', action='append', required=True)
    p.add_argument('--alns-fixed', default=None)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    mcts = {}
    for f in args.mcts:
        for r in load_rows(f):
            mcts[(r['case'], r['seed'])] = r
    anytime = {}
    for f in args.alns_anytime:
        for r in load_rows(f):
            anytime[(r['case'], r['seed'])] = r
    fixed = {}
    if args.alns_fixed:
        for r in load_rows(args.alns_fixed):
            fixed[(r['case'], r['seed'])] = r

    rows = []
    for key in sorted(mcts):
        case, seed = key
        m = mcts[key]
        a = anytime.get(key)
        f = fixed.get(key)
        row = {'case': case, 'seed': seed,
               'mcts_obj': m.get('objective'), 'mcts_valid': m.get('valid', False),
               'mcts_seconds': m.get('seconds')}
        if a is not None:
            row['alns_seconds'] = a.get('seconds')
            row['alns_obj_at_mcts_time'] = (
                alns_at_time(a, m['seconds']) if m.get('seconds') else a.get('objective'))
            row['alns_obj_full'] = a.get('objective')
        if f is not None:
            row['alns_obj_8iter'] = f.get('objective')
            row['alns_seconds_8iter'] = f.get('seconds')
        # verdicts (lower objective is better; |gap| < 1e-9 counts as tie)
        for tag, akey in (('vs_matched', 'alns_obj_at_mcts_time'),
                          ('vs_full', 'alns_obj_full'),
                          ('vs_8iter', 'alns_obj_8iter')):
            if row.get('mcts_valid') and row.get(akey) is not None:
                d = row[akey] - row['mcts_obj']
                row[tag] = 'W' if d > 1e-9 else ('L' if d < -1e-9 else 'T')
                denom = abs(row[akey]) or 1.0
                row[tag + '_rel'] = round(d / denom, 5)
            else:
                row[tag] = 'n/a'
        # portfolio: best verified among methods that ran
        cand = [x for x in (row.get('mcts_obj') if row.get('mcts_valid') else None,
                            row.get('alns_obj_at_mcts_time')) if x is not None]
        row['portfolio_obj'] = min(cand) if cand else None
        rows.append(row)

    def tally(tag):
        w = sum(1 for r in rows if r.get(tag) == 'W')
        t = sum(1 for r in rows if r.get(tag) == 'T')
        l = sum(1 for r in rows if r.get(tag) == 'L')
        rels = [r[tag + '_rel'] for r in rows if r.get(tag) == 'W']
        worst = min([r[tag + '_rel'] for r in rows if r.get(tag) == 'L'] or [0.0])
        n = w + t + l
        return {'wins': w, 'ties': t, 'losses': l, 'n': n,
                'win_rate': round(w / n, 4) if n else None,
                'mean_rel_gain_when_winning': round(sum(rels) / len(rels), 5) if rels else 0.0,
                'worst_regression': round(worst, 5)}

    # portfolio vs ALNS-matched: portfolio never worse than ALNS?
    pw = pt = pl = 0
    for r in rows:
        a = r.get('alns_obj_at_mcts_time')
        p_ = r.get('portfolio_obj')
        if a is None or p_ is None:
            continue
        d = a - p_
        if d > 1e-9:
            pw += 1
        elif d < -1e-9:
            pl += 1
        else:
            pt += 1
    summary = {
        'matched_budget': tally('vs_matched'),
        'alns_full_budget': tally('vs_full'),
        'alns_8iter': tally('vs_8iter'),
        'portfolio_vs_alns_matched': {'wins': pw, 'ties': pt, 'losses': pl,
                                      'never_worse': pl == 0},
    }
    out = {'summary': summary, 'rows': rows}
    txt = json.dumps(out, indent=2)
    print(txt)
    if args.out:
        with open(args.out, 'w') as fo:
            fo.write(txt + '\n')
        print('saved', args.out)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Branch-value gate for value-screened ALNS.

Hypothesis under test: a scorer V(s, pair) trained to predict the *downstream*
ALNS outcome (best verified objective after `cont` more random-ruin iterations
from that branch) ranks ruin pairs better than the immediate post-repair
objective (the exhaustive-oracle criterion) and better than random, on
held-out seeds.

Gate (pre-registered): mean per-state Spearman rho on val seeds
  rho >= 0.30 -> build the screened ALNS
  rho <  0.15 -> stop: branch value is not learnable in this regime
"""
import argparse
import itertools
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

import _bootstrap  # noqa: F401
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_rl_alns_ruin import evaluate, features, ruin_and_recreate

from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.paths import ARTIFACTS_DIR

DIM = 36  # 13+13 job feats + 3 |diff| + 6 pair feats + 2 state feats


def continue_alns(instance, order, iters, rng, k=2):
    out0 = evaluate(instance, order)
    best = out0[1] if out0 is not None else None
    current = list(order)
    for _ in range(iters):
        if len(current) <= k:
            break
        ruined = rng.sample(current, k)
        current, sol, obj = ruin_and_recreate(instance, current, ruined)
        if sol is not None and (best is None or obj < best):
            best = obj
    return best


def collect(instance, n_states, n_pairs, cont_iters, rng, k=2):
    due = {o['id']: o['due'] for o in instance['orders']}
    order = sorted([j['id'] for j in instance['jobs']],
                   key=lambda j: (due[next(x['order'] for x in instance['jobs']
                                            if x['id'] == j)], j))
    base = evaluate(instance, order)
    if base is None:
        return []
    init_obj = max(1.0, float(base[1]))
    jobs = {j['id']: j for j in instance['jobs']}
    current, cur_obj = list(order), init_obj
    records = []
    for step in range(n_states):
        n = len(current)
        if n <= k:
            break
        all_pairs = list(itertools.combinations(range(n), 2))
        pairs = all_pairs if len(all_pairs) <= n_pairs else rng.sample(
            all_pairs, n_pairs)
        x = features(instance, current)
        valid_next = []
        for i, j in pairs:
            ruined = [current[i], current[j]]
            rebuilt, sol, o0 = ruin_and_recreate(instance, current, ruined)
            if sol is None:
                label = cur_obj
                valid = 0
            else:
                cont_rng = random.Random((i + 1) * 100003 + (j + 1) * 999983)
                down = continue_alns(instance, rebuilt, cont_iters, cont_rng, k)
                label = min(down, o0) if down is not None else o0
                valid = 1
                valid_next.append((rebuilt, o0))
            ji, jj = jobs[current[i]], jobs[current[j]]
            records.append({
                'step': step, 'i': i, 'j': j,
                'xi': x[i].tolist(), 'xj': x[j].tolist(),
                'rank_gap': abs(i - j) / n, 'ri': i / n, 'rj': j / n,
                'same_order': float(ji['order'] == jj['order']),
                'same_product': float(ji['product'] == jj['product']),
                'cur_ratio': cur_obj / init_obj, 'step_ratio': step / n_states,
                'o0_ratio': (o0 if o0 is not None else cur_obj) / init_obj,
                'label_ratio': label / init_obj,
                'valid': valid,
            })
        if not valid_next:
            break
        current, cur_obj = valid_next[rng.randrange(len(valid_next))]
    return records


def rec_vector(r):
    xi, xj = r['xi'], r['xj']
    diff = [abs(a - b) for a, b in zip(xi[:3], xj[:3])]
    return (xi + xj + diff + [r['rank_gap'], r['ri'], r['rj'], r['same_order'],
                              r['same_product'], r['cur_ratio'],
                              r['step_ratio']])


class PairValue(nn.Module):
    def __init__(self, dim=DIM, hidden=96):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        m = (i + j) / 2.0
        for t in range(i, j + 1):
            r[order[t]] = m
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 0 or vb <= 0:
        return None
    return cov / math.sqrt(va * vb)


def spearman(a, b):
    if len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return pearson(ranks(a), ranks(b))


def group_by_state(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['case'], r['seed'], r['step']), []).append(r)
    return list(groups.values())


def evaluate_ranker(score_fn, groups, ks=(1, 4, 8)):
    rhos, hits = [], {k: [] for k in ks}
    for g in groups:
        labels = [r['label_ratio'] for r in g]
        scores = score_fn(g)
        rho = spearman(scores, labels)
        if rho is not None:
            rhos.append(-rho)
        true_best = min(range(len(g)), key=lambda i: labels[i])
        order = sorted(range(len(g)), key=lambda i: scores[i], reverse=True)
        for k in ks:
            hits[k].append(1.0 if true_best in order[:k] else 0.0)
    out = {'states': len(groups), 'rho_mean': (sum(rhos) / len(rhos) if rhos else None),
           'rho_n': len(rhos)}
    for k in ks:
        out[f'top{k}_hit'] = sum(hits[k]) / len(hits[k]) if hits[k] else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases', default='6x2,12x4')
    ap.add_argument('--train-seeds', default='0,1,2,3,4,5')
    ap.add_argument('--val-seeds', default='6,7,20')
    ap.add_argument('--states', type=int, default=4)
    ap.add_argument('--pairs', type=int, default=16)
    ap.add_argument('--cont', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--skip-collect', action='store_true')
    ap.add_argument('--data', default='')
    ap.add_argument('--out', default=str(ARTIFACTS_DIR / 'rl' / 'pair_value_gate.json'))
    ap.add_argument('--model', default=str(ARTIFACTS_DIR / 'rl' / 'pair_value.pt'))
    args = ap.parse_args()

    cases = []
    for raw in args.cases.split(','):
        c, v = (int(x) for x in raw.lower().split('x'))
        cases.append((c, v, raw))
    train_seeds = [int(x) for x in args.train_seeds.split(',')]
    val_seeds = [int(x) for x in args.val_seeds.split(',')]

    data_path = args.data or str(Path(args.out).with_suffix('.data.json'))
    if args.skip_collect and Path(data_path).exists():
        payload = json.loads(Path(data_path).read_text())
        train_rows, val_rows = payload['train'], payload['val']
    else:
        train_rows, val_rows = [], []
        t0 = time.perf_counter()
        for c, v, raw in cases:
            for seed in train_seeds + val_seeds:
                inst = semi_real_instance(seed=seed, n_coils=c, n_vehicles=v)
                active = max_feasible_fleet(inst)
                if len(active) < len(inst['vehicles']):
                    inst = with_active_fleet(inst, active)
                rows = collect(inst, args.states, args.pairs, args.cont,
                               random.Random(seed * 7919 + c))
                for r in rows:
                    r['case'], r['seed'] = raw, seed
                dst = train_rows if seed in train_seeds else val_rows
                dst.extend(rows)
                print(f'{raw} seed={seed} samples={len(rows)} '
                      f'({"train" if seed in train_seeds else "val"}) '
                      f'elapsed={time.perf_counter()-t0:.0f}s', flush=True)
        Path(data_path).parent.mkdir(parents=True, exist_ok=True)
        Path(data_path).write_text(json.dumps(
            {'params': vars(args), 'train': train_rows, 'val': val_rows},
            indent=1) + '\n')
        print(f'saved {data_path}')

    if not train_rows or not val_rows:
        print('insufficient data')
        return 2

    torch.manual_seed(0)
    model = PairValue()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_groups = group_by_state(train_rows)
    for epoch in range(1, args.epochs + 1):
        total, count = 0.0, 0
        for g in train_groups:
            X = torch.tensor([rec_vector(r) for r in g], dtype=torch.float32)
            y = [r['label_ratio'] for r in g]
            s = model(X)
            loss, npairs = torch.tensor(0.0), 0
            for a in range(len(g)):
                for b in range(len(g)):
                    if y[a] < y[b] - 1e-9:
                        loss = loss + torch.nn.functional.softplus(
                            -(s[a] - s[b]))
                        npairs += 1
            if npairs == 0:
                continue
            loss = loss / npairs
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()); count += 1
        if epoch % 25 == 0 or epoch == 1:
            print({'epoch': epoch, 'pair_loss': round(total / max(1, count), 4)},
                  flush=True)

    val_groups = group_by_state(val_rows)
    with torch.no_grad():
        val_scores = [model(torch.tensor(
            [rec_vector(r) for r in g], dtype=torch.float32)).tolist()
            for g in val_groups]
    rhos, hits = [], {1: [], 4: [], 8: []}
    for g, X in zip(val_groups, val_scores):
        labels = [r['label_ratio'] for r in g]
        rho = spearman(X, labels)
        if rho is not None:
            rhos.append(-rho)
        tb = min(range(len(g)), key=lambda i: labels[i])
        order = sorted(range(len(g)), key=lambda i: X[i], reverse=True)
        for k in hits:
            hits[k].append(1.0 if tb in order[:k] else 0.0)
    learned = {'states': len(val_groups),
               'rho_mean': sum(rhos) / len(rhos) if rhos else None,
               'rho_n': len(rhos)}
    for k in hits:
        learned[f'top{k}_hit'] = sum(hits[k]) / len(hits[k]) if hits[k] else None

    immediate = evaluate_ranker(
        lambda g: [-r['o0_ratio'] for r in g], val_groups)
    n_pairs = args.pairs
    random_ref = {'rho_mean': 0.0,
                  'top1_hit': 1.0 / n_pairs, 'top4_hit': min(1.0, 4.0 / n_pairs),
                  'top8_hit': min(1.0, 8.0 / n_pairs)}
    # o0 vs label correlation diagnoses whether downstream labels add signal
    o0_label_rhos = []
    for g in val_groups:
        rho = spearman([r['o0_ratio'] for r in g],
                       [r['label_ratio'] for r in g])
        if rho is not None:
            o0_label_rhos.append(rho)

    rho = learned['rho_mean']
    gate = ('proceed' if rho is not None and rho >= 0.30
            else 'stop' if rho is not None and rho < 0.15 else 'ambiguous')
    result = {'generated_at': datetime.now().isoformat(timespec='seconds'),
              'params': vars(args),
              'train_samples': len(train_rows), 'val_samples': len(val_rows),
              'val_states': len(val_groups),
              'learned': learned, 'immediate_oracle': immediate,
              'random_reference': random_ref,
              'o0_vs_label_spearman_mean':
                  (sum(o0_label_rhos) / len(o0_label_rhos)
                   if o0_label_rhos else None),
              'gate': gate}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'dim': DIM}, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f'saved {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

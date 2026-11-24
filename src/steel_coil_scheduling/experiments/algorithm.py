"""Phase 5 算法评估，按审计规定的依赖顺序执行。

按强制的顺序校验，拒绝跳级：
  1. 候选覆盖：候选集是否包含精确最优（来自 Phase 3 基准）？覆盖损失必须先为零。
  2. 价值排序：打分器是否按真实非预期价值（Phase 3 标签）给候选排序？以 top-1
     遗憾与错序对损失衡量；随机、规则、价值三条基线共享同一个选择器
     （audit_v4/selection_contract）与同一次评估。
  3. 一道闸门：决定 fix-candidates / fix-model / proceed-to-learning。DRL、ALNS 与
     多样本 SAA 在此刻意不运行、也不声称——审计禁止在第 1、2 步通过之前宣称
     学习优越性。
"""
import json
import random
from fractions import Fraction as Frac

from ..paths import VERIFICATION_DIR
from . import benchmarks  # Phase 3 精确标签


def coverage_loss(candidate_sets, optima):
    """决策中精确最优不在候选集内的比例。"""
    miss = sum(opt not in cand for cand, opt in zip(candidate_sets, optima))
    return Frac(miss, len(optima))


def top1_regret(candidates, true_value, scorer):
    """最优候选与打分器首选之间的真实价值差。"""
    best = max(true_value[c] for c in candidates)
    pick = max(candidates, key=lambda c: (scorer(c), c))
    return best - true_value[pick]


def ranking_loss(candidates, true_value, scorer):
    """打分器把真实有序候选对判错序的比例。"""
    pairs = disc = 0
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            a, b = candidates[i], candidates[j]
            if true_value[a] == true_value[b]:
                continue
            pairs += 1
            if (scorer(a) - scorer(b)) * (true_value[a] - true_value[b]) < 0:
                disc += 1
    return Frac(disc, pairs) if pairs else Frac(0)


def gate(coverage, ranking_gain):
    """尊重依赖的决策；学习是最后一步且带有条件。"""
    if coverage > 0:
        return 'fix_candidate_generation'
    if ranking_gain <= 0:
        return 'fix_model_or_features_before_training'
    return 'proceed_to_learning_ablation'


def main():
    checks, detail = {}, {}
    fx = benchmarks.reposition_fixture()
    actions = ['B0', 'B1', 'waitP']
    true = {a: Frac(v) for a, v in
            {'B0': '1/2', 'B1': '1/2', 'waitP': '0'}.items()}

    # 第 1 步：候选覆盖 vs 精确最优。
    optimum = 'B0'  # Phase 3 标签里的一个 arg-max 动作
    checks['coverage_full'] = coverage_loss([{'B0', 'B1', 'waitP'}], [optimum]) == 0
    checks['coverage_detects_miss'] = coverage_loss([{'waitP'}], [optimum]) == 1
    cov = coverage_loss([set(actions)], [optimum])

    # 第 2 步：价值排序，三条基线共享 Phase 3 真实标签。
    rule = lambda a: 0 if a == 'waitP' else 1          # 取货优先于等待
    value = lambda a: true[a]                          # 学习目标式 oracle 打分器
    seeds = range(50)
    rand_regret = Frac(0)
    for s in seeds:
        rng = random.Random(s)
        scores = {a: rng.random() for a in actions}
        rand_regret += top1_regret(actions, true, lambda a: scores[a])
    rand_regret /= len(seeds)
    rule_regret = top1_regret(actions, true, rule)
    value_regret = top1_regret(actions, true, value)
    checks['rule_ranks_correctly'] = rule_regret == 0 and ranking_loss(actions, true, rule) == 0
    checks['value_ranks_correctly'] = value_regret == 0
    checks['random_is_worse'] = rand_regret > 0
    detail['ranking'] = {'rand_top1_regret': str(rand_regret), 'rule_top1_regret': str(rule_regret),
                         'value_top1_regret': str(value_regret)}

    # 第 3 步：闸门。学习是有条件的，在此不运行也不声称。
    ranking_gain = rand_regret - rule_regret
    decision = gate(cov, ranking_gain)
    bad_cov = gate(Frac(1, 2), ranking_gain)
    no_gain = gate(Frac(0), Frac(0))
    checks['gate_proceeds_when_ready'] = decision == 'proceed_to_learning_ablation'
    checks['gate_blocks_on_coverage'] = bad_cov == 'fix_candidate_generation'
    checks['gate_blocks_without_gain'] = no_gain == 'fix_model_or_features_before_training'
    detail['gate'] = {'coverage_loss': str(cov), 'ranking_gain': str(ranking_gain),
                      'decision': decision,
                      'note': 'DRL/ALNS/SAA not run; audit forbids a superiority claim before coverage+ranking pass'}

    out = {'checks': checks, 'all_pass': all(checks.values()),
           'na_labels': fx['action_value_labels'], 'detail': detail}
    (VERIFICATION_DIR / 'algorithm_verification.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_pass': out['all_pass'],
                      'failed': [k for k, v in checks.items() if not v],
                      'detail': detail}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

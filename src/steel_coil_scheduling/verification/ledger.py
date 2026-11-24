"""Step 0 审计：每条账本 VALID 必须能追溯到总耦合模型中的真实断言。

读取 completeness_ledger.json，对每条目：
  * VALID           -> 'where' 不得指向参考验证器（自检），且 'check' token 必须出现
                       在 file_map[where] 指向的文件中（总耦合模型 / 回放）。
  * CERTIFIED_UNIT  -> 'where' 必须指向参考验证器，且 'check' token 必须出现在其中
                       （单元测过的证书，尚非模型约束）。
  * REDUCED / NOT_ASSESSED / FAIL / BLOCKED -> 无需集成 token。

这阻止了「验证器自检 == 模型 VALID」的过度主张：一条无法追溯到
模型 / 回放断言的 VALID 会让审计失败。

运行时错误 / 审计字符串保持英文——它们是契约。
"""
import json
import sys

from ..paths import PROJECT_ROOT, VERIFICATION_DIR

# 参考验证器（自检模块）：VALID 不得指向它，CERTIFIED_UNIT 必须指向它。
VERIFIER_PATH = 'src/steel_coil_scheduling/experiments/reference_verifier.py'


def audit():
    led = json.loads((VERIFICATION_DIR / 'completeness_ledger.json').read_text())
    fmap = led['file_map']
    cache = {}

    def body(fname):
        if fname not in cache:
            cache[fname] = (PROJECT_ROOT / fname).read_text()
        return cache[fname]

    # 执行检查：总耦合模型自身的验证记录必须 all_pass。仅凭 token 存在没有意义，
    # 若模型当前未过门（审计恰好抓过这个缺口：token 找到但验证 all_pass=false）。
    exec_blockers = []
    try:
        ver = json.loads((VERIFICATION_DIR / 'unified_full_verification.json').read_text())
        if not ver.get('all_pass'):
            exec_blockers.append(
                f"unified_full_verification.json all_pass=false "
                f"(status={ver.get('status')}, failed={ [k for k, v in ver.get('checks', {}).items() if not v] })")
    except FileNotFoundError:
        exec_blockers.append('unified_full_verification.json missing: run run_unified first')
    for name in ('reference_verification.json', 'causal_u3_verification.json',
                 'catalog_gen_verification.json', 'negcontrols_verification.json'):
        try:
            if not json.loads((VERIFICATION_DIR / name).read_text()).get('all_pass'):
                exec_blockers.append(f'{name} all_pass=false')
        except FileNotFoundError:
            exec_blockers.append(f'{name} missing: run its module first')

    violations = []
    for key, e in led['ledger'].items():
        st = e['status']
        if st == 'VALID':
            where = e.get('where')
            if where is None or where not in fmap:
                violations.append(f'{key}: VALID without a valid where')
                continue
            if fmap[where] == VERIFIER_PATH:
                violations.append(f'{key}: VALID may not point at reference_verifier.py '
                                  f'(verifier-only -> CERTIFIED_UNIT)')
                continue
            chk = e.get('check')
            if not chk or chk not in body(fmap[where]):
                violations.append(f'{key}: VALID check token {chk!r} not found in {fmap[where]}')
        elif st == 'CERTIFIED_UNIT':
            where = e.get('where')
            if where is None or fmap.get(where) != VERIFIER_PATH:
                violations.append(f'{key}: CERTIFIED_UNIT must point at reference_verifier.py')
                continue
            chk = e.get('check')
            if not chk or chk not in body(VERIFIER_PATH):
                violations.append(f'{key}: CERTIFIED_UNIT check token {chk!r} not found in '
                                  f'reference_verifier.py')
        elif st not in ('REDUCED', 'NOT_ASSESSED', 'FAIL', 'BLOCKED'):
            violations.append(f'{key}: unknown status {st}')

    tally = {}
    for e in led['ledger'].values():
        tally[e['status']] = tally.get(e['status'], 0) + 1
    out = {'all_pass': not violations and not exec_blockers,
           'exec_blockers': exec_blockers, 'violations': violations, 'tally': tally}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if (not violations and not exec_blockers) else 1


if __name__ == '__main__':
    sys.exit(audit())

"""数据契约的编排验证：把字段契约与独立回放串起来。

这里是分层架构里唯一能同时 import 数据契约与验证层的地方，承载在
``contract.py`` / ``generator.py`` 之上编排出的两个独立 main：

- ``run_schema_assessment`` —— 对 legacy 与全模式实例各跑一次字段契约评估，并用
  pilot 独立回放检查全模式实例在共享子集上仍合法，产物
  ``schema_assessment.json``（文件名不变）。
- ``run_schema_full``       —— 按 CLOSURE_SCOPE.md 第 6 节的规模分层（closure /
  throughput / scale-boundary）构建半真实实例并逐项报告字段缺失，产物
  ``schema_full_report.json`` + ``semi_real_instance.json``（文件名不变）。
"""
import json

from ..data.contract import assess_fields, read_full_schema
from ..data.generator import enrich_full_instance, semi_real_instance
from ..legacy import integrated_pilot as pilot
from ..paths import REPORTS_DIR, SYNTHETIC_DIR, VERIFICATION_DIR
from ..verification import pilot_replay


def run_schema_assessment():
    """字段契约评估 + 全模式实例在共享子集上的独立回放。"""
    legacy = pilot.generate_instance(0, 2)
    full = enrich_full_instance(legacy)
    legacy_report, full_report = assess_fields(legacy), assess_fields(full)
    # 富化后的实例仍必须能在共享子集上通过独立裁判回放。fallback 编排读取锁定
    # pilot 的 route_templates，故用原始实例生成排程。
    schedule = pilot.fallback_schedule(legacy)
    record = {'instance': full, 'status': 'FALLBACK',
              'solution_source': 'EDD_fallback', **schedule}
    replay = pilot_replay.validate(record)
    out = {'legacy_assessment': legacy_report, 'full_assessment': full_report,
           'full_instance_replay': {'valid': replay['valid'],
                                    'checks': replay['check_count'],
                                    'errors': replay['errors']}}
    (VERIFICATION_DIR / 'schema_assessment.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'legacy_not_assessed': legacy_report['_summary']['not_assessed'],
                      'full_present': full_report['_summary']['present'],
                      'full_not_assessed': full_report['_summary']['not_assessed'],
                      'full_replay_valid': replay['valid'],
                      'full_replay_checks': replay['check_count'],
                      'full_replay_errors': len(replay['errors'])}, ensure_ascii=False, indent=2))


def run_schema_full():
    """规模分层实例矩阵 + 逐项字段存在性报告。"""
    # 规模分层矩阵（CLOSURE_SCOPE.md 第 6 节）：
    #   closure        4-6 卷 / 2-4 车 : 闭包 + 全部负控制
    #   throughput     12x4（亦 16x4）: 端到端可运行证据
    #   scale-boundary 40x6           : 记为搜索预算边界，绝非闭包判据
    tiers = [('closure', semi_real_instance(seed=7, n_coils=5, n_vehicles=2)),
             ('throughput', semi_real_instance(seed=7, n_coils=12, n_vehicles=4)),
             ('scale-boundary', semi_real_instance(seed=7, n_coils=40, n_vehicles=6))]
    reports = {}
    inst_path = SYNTHETIC_DIR / 'semi_real_instance.json'
    out = {}
    for tier, inst in tiers:
        rep = read_full_schema(inst)
        reports[tier] = {'missing_fields': rep['missing'],
                         'scale': {'coils': len(inst['jobs']),
                                   'vehicles': len(inst['vehicles']),
                                   'orders': len(inst['orders'])},
                         'provenance': inst['provenance'], 'tier': inst['tier']}
        if tier == 'scale-boundary':
            inst_path.write_text(json.dumps(inst, ensure_ascii=False, indent=1) + '\n')
            out['instance_file'] = inst_path.name
    out['tiers'] = reports
    (REPORTS_DIR / 'schema_full_report.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'tiers': {k: {'scale': v['scale'],
                                    'missing': v['missing_fields'],
                                    'provenance': v['provenance']}
                                    for k, v in reports.items()},
                      'instance': out.get('instance_file')},
                     ensure_ascii=False, indent=2))


def main():
    run_schema_assessment()
    run_schema_full()


if __name__ == '__main__':
    main()

"""总耦合模型：把源匹配与车次级多卷二维装载合并到单一 CP。

把新卷/库存源匹配与车次级多卷二维装载合并成一个 CP：车次有可变起点——
G 车次载新卷、B 车次载库存卷，每个钢卷映射到一个起点匹配
的车次。一个实例同时覆盖源匹配（C1）、多卷二维装载（C7）、异质机器 + 换型 +
维护（C3）、包装、交叉口冲突区（C11）、有限停车（C9）、无瞬移车辆回路（C8）以及
字典序目标（U1/U2/U3）。

模型只依赖数据层与几何层，绝不 import 验证层；解由 verification/replays.py 的
replay_full 独立回放（不复用任何 CP 约束）。
"""
from collections import defaultdict

from ortools.sat.python import cp_model

from ..geometry.motion import reposition_cost, route_template2
from .common import solve
from .machine import sequence_machine


class FullModel:
    def __init__(self, instance, force_stock=(), force_delta=(), force_buffer=(),
                 symmetry=False, relax=()):
        # ``relax`` 只做减法：列出的约束族被**移除**，用于 Benders 主问题（松驰）。
        # 主问题的可行集必须是全模型可行集的超集，否则割会切掉最优解。
        self.relax = set(relax)
        self.instance = instance
        self.cp_model = cp_model.CpModel()
        self.U = instance['U']
        self.symmetry = symmetry
        self.force_stock = set(force_stock)
        self.force_delta = set(force_delta)
        self.force_buffer = set(force_buffer)
        self.coil = {}
        self.gtrips, self.btrips = [], []
        self.stock_users = defaultdict(list)
        self.build()

    def is_relaxed(self, family):
        return family in self.relax

    def new_var(self, name, lo=0, hi=None):
        return self.cp_model.NewIntVar(lo, self.U if hi is None else hi, name)

    def build(self):
        m, ins = self.cp_model, self.instance
        proc_items, pack_items = defaultdict(list), defaultdict(list)
        for j in ins['jobs']:
            jid = j['id']
            n = m.NewBoolVar(jid + ':new')
            uses = {}
            for s in ins['inventory_pool']:
                # Step 4: 多维兼容（产品/规格/表面）。库存项只有在每个声明维度都
                # 匹配时才成为选项。
                dims = ins.get('compat_dims', ['product'])
                if all(s.get(d) == j.get(d) for d in dims):
                    u = m.NewBoolVar(f"{jid}:use:{s['id']}")
                    uses[s['id']] = u
                    self.stock_users[s['id']].append((u, jid))
            m.Add(n + sum(uses.values()) == 1)
            if jid in self.force_stock:
                m.Add(n == 0)
            dlt = m.NewBoolVar(jid + ':delta')  # A4: 设备直装，仅新卷
            m.AddImplication(dlt, n)
            if jid in self.force_delta:
                m.Add(dlt == 1)
            buf = m.NewBoolVar(jid + ':buf')  # C2: 新卷经缓存 G->B->P
            m.AddImplication(buf, n)
            m.Add(dlt + buf <= 1)  # 直装与缓存互斥
            if jid in self.force_buffer:
                m.Add(buf == 1)
            proc_end = self.new_var(jid + ':F')
            xs, pc = [], []
            for g in j['eligible_machines']:
                pres = m.NewBoolVar(f'{jid}:proc:{g}')
                s_, f_ = self.new_var(f'{jid}:S:{g}'), self.new_var(f'{jid}:F:{g}')
                iv = m.NewOptionalIntervalVar(s_, j['processing_by_machine'][g], f_, pres, f'{jid}:pi:{g}')
                m.Add(proc_end == f_).OnlyEnforceIf(pres)
                proc_items[g].append({'pres': pres, 'start': s_, 'end': f_, 'iv': iv, 'prod': j['product']})
                pc.append((g, pres, s_, f_))
                xs.append(pres)
            m.Add(sum(xs) == n)
            pack_start, pack_end = self.new_var(jid + ':SP'), self.new_var(jid + ':CP')
            ps, kc = [], []
            for p in j['eligible_packagers']:
                pres = m.NewBoolVar(f'{jid}:pack:{p}')
                s_, c_ = self.new_var(f'{jid}:SP:{p}'), self.new_var(f'{jid}:CP:{p}')
                iv = m.NewOptionalIntervalVar(s_, j['packaging_by_packager'][p], c_, pres, f'{jid}:ki:{p}')
                m.Add(pack_start == s_).OnlyEnforceIf(pres)
                m.Add(pack_end == c_).OnlyEnforceIf(pres)
                pack_items[p].append({'pres': pres, 'start': s_, 'end': c_, 'iv': iv, 'prod': j['product']})
                kc.append((p, pres, s_, c_))
                ps.append(pres)
            m.Add(sum(ps) == 1)
            # C13/U3: B_machine 是加工后的机器驻留 F-E，不是物料就绪等待 t0-release。
            # 从选定机器钉死它。
            bm = self.new_var(jid + ':bmachine')
            m.Add(bm == 0).OnlyEnforceIf(n.Not())
            for g, pres, s_, f_ in pc:
                m.Add(bm == f_ - s_ - j['processing_by_machine'][g]).OnlyEnforceIf(pres)
            self.coil[jid] = {'j': j, 'new': n, 'uses': uses, 'proc_end': proc_end,
                              'pack_start': pack_start, 'pack_end': pack_end, 'delta': dlt, 'buf': buf,
                              'proc_choices': pc, 'pack_choices': kc,
                              'bmachine': bm,
                              'LSc': self.new_var(jid + ':LSc'), 'UEc': self.new_var(jid + ':UEc'),
                              'gbLS': self.new_var(jid + ':gbLS'), 'gbUE': self.new_var(jid + ':gbUE'),
                              'member': {}}
        # Step 2: 货台放置/朝向见证（回放强制二维证书）。放置是 AABB 左下角；边界
        # 用每个钢卷自身足迹相对它可能乘坐的最小货台。
        for jid, cc in self.coil.items():
            j = cc['j']
            dw = max(v['deck_width'] for v in ins['vehicles'])
            dl = max(v['deck_length'] for v in ins['vehicles'])
            cc['px'] = m.NewIntVar(0, max(0, dw - j['width']), jid + ':px')
            cc['py'] = m.NewIntVar(0, max(0, dl - j['length']), jid + ':py')
            cc['theta'] = m.NewIntVar(0, 90, jid + ':theta')
        self._trips(proc_items, pack_items)

    def _make_trips(self, tag, route, count, resources, park, dock):
        m, ins = self.cp_model, self.instance
        src, dst = route['source'], route['destination']
        trips = []
        for t in range(count):
            used = m.NewBoolVar(f'{tag}{t}:used')
            LS, LE = self.new_var(f'{tag}{t}:LS'), self.new_var(f'{tag}{t}:LE')
            D, A, UE = self.new_var(f'{tag}{t}:D'), self.new_var(f'{tag}{t}:A'), self.new_var(f'{tag}{t}:UE')
            m.Add(LE == LS + 1)
            m.Add(D >= LE)
            m.Add(D == LE).OnlyEnforceIf(used.Not())   # 未用车间不产生道路层驻留
            m.Add(A == D + route['duration'])
            m.Add(UE == A + 1)
            for seg in route['path']:
                st = self.new_var(f'{tag}{t}:rs:{seg["resource"]}')
                m.Add(st == D + seg['offset'])
                resources[seg['resource']].append(
                    m.NewOptionalFixedSizeIntervalVar(st, seg['duration'], used, f'{tag}{t}:{seg["resource"]}'))
            avs = [(m.NewBoolVar(f'{tag}{t}:veh:{v["id"]}'), v) for v in ins['vehicles']]
            m.Add(sum(a for a, _ in avs) == used)
            osz = self.new_var(f'{tag}{t}:osz')
            m.Add(osz == D - LS)
            park[src].append(m.NewOptionalIntervalVar(LS, osz, D, used, f'{tag}{t}:pO'))
            dsz = self.new_var(f'{tag}{t}:dsz')
            m.Add(dsz == UE - A)
            park[dst].append(m.NewOptionalIntervalVar(A, dsz, UE, used, f'{tag}{t}:pP'))
            # 泊位预留：装载占用 src 一个装货位 [LS, LE)，卸载占用 dst 一个卸货位 [A, UE)
            dock[src].append(m.NewOptionalFixedSizeIntervalVar(LS, 1, used, f'{tag}{t}:dockO'))
            dock[dst].append(m.NewOptionalFixedSizeIntervalVar(A, 1, used, f'{tag}{t}:dockP'))
            # Step 3: 接货队列。每次卸载在 UE 之后占用一个接货位 RECEPTION 时长。
            rec_iv = m.NewOptionalFixedSizeIntervalVar(
                UE, ins.get('reception_time', 1), used, f'{tag}{t}:recept')
            self._recept.append(rec_iv)
            trips.append({'origin': src, 'dest': dst, 'used': used, 'LS': LS, 'LE': LE, 'D': D, 'A': A,
                          'UE': UE, 'vehicles': avs, 'members': []})
        # 同一路线组内的车次完全可互换；固定“已用车次是前缀 + 按装载时刻排序”
        # 只打破置换对称性。实测在 12×4 上会显著恶化搜索，故只作为显式可选项。
        if self.symmetry:
            for left, right in zip(trips, trips[1:]):
                m.AddImplication(right['used'], left['used'])
                m.Add(left['LS'] <= right['LS']).OnlyEnforceIf(right['used'])
        return trips

    def _trips(self, proc_items, pack_items):
        m, ins = self.cp_model, self.instance
        coils = list(self.coil)
        resources, park, dock = defaultdict(list), defaultdict(list), defaultdict(list)
        self._recept = []
        # 每组车次数量的硬上界。每个已用车次至少装 1 个钢卷（见下方
        # used <= sum(members)），因此某组的车次数不会超过它能服务的钢卷数。
        # 这不损失任何可行解，只是不为装不下的候选车次建变量。
        #
        #   G->P : 只服务新卷直达                        <= 新卷数
        #   B->P : 服务库存卷 + 缓存卷的第二腿            <= 库存数 + 可替代的新卷数
        #   G->B : 只服务缓存卷（缓存卷必然是新卷）        <= 新卷数
        dims = ins.get('compat_dims', ['product'])
        pool = ins['inventory_pool']
        n_new = sum(1 for j in ins['jobs'] if not j.get('initial_stock_id'))
        n_stock = sum(1 for j in ins['jobs'] if j.get('initial_stock_id'))
        n_has_stock_option = sum(
            1 for j in ins['jobs']
            if any(all(p.get(d) == j.get(d) for d in dims) for p in pool))
        total = len(coils)
        cap_g = min(total, n_new)
        # B->P 服务的是"在 B 起运的货"：库存卷一定在 B；新卷只有在选了库存源或
        # 走了缓存时才出现在 B。上界取 库存数 + 能用库存替代的新卷数。
        cap_b = min(total, n_stock + n_has_stock_option)
        cap_gb = min(total, n_new)
        self.gtrips = self._make_trips('G', ins['routes']['G'], cap_g, resources, park, dock)    # G->P
        self.btrips = self._make_trips('B', ins['routes']['B'], cap_b, resources, park, dock)    # B->P
        self.gbtrips = self._make_trips('GB', ins['routes']['GB'], cap_gb, resources, park, dock)  # G->B 预移
        self._dock = dock
        alltrips = self.gtrips + self.btrips + self.gbtrips
        ng, nb = len(self.gtrips), len(self.btrips)
        gp_idx = set(range(0, ng))
        bp_idx = set(range(ng, ng + nb))
        gb_idx = set(range(ng + nb, len(alltrips)))
        for ti, tr in enumerate(alltrips):
            members = []
            for c in coils:
                mv = m.NewBoolVar(f'{c}@{ti}')
                self.coil[c]['member'][ti] = mv
                members.append((c, mv))
                m.AddImplication(mv, tr['used'])
                if tr['dest'] == 'P':   # 交付腿设定钢卷的 LSc/UEc
                    m.Add(self.coil[c]['LSc'] == tr['LS']).OnlyEnforceIf(mv)
                    m.Add(self.coil[c]['UEc'] == tr['UE']).OnlyEnforceIf(mv)
                else:                   # G->B 预移设定 gbLS/gbUE
                    m.Add(self.coil[c]['gbLS'] == tr['LS']).OnlyEnforceIf(mv)
                    m.Add(self.coil[c]['gbUE'] == tr['UE']).OnlyEnforceIf(mv)
            tr['members'] = members
            m.Add(tr['used'] <= sum(mv for _, mv in members))
            # Step 4: 异质车辆能力。装载包络的扫掠转弯半径必须能放入分配车辆的转弯
            # 能力；扫掠随共载钢卷数增长，故需求是成员数的非降函数，绑定检查是实际
            # 成员数处的包络。最简可靠形式：2 卷（最大）包络扫掠必须能放入任何可能
            # 承接 2 卷车次的车辆；逐能力过滤在回放中精确完成。
            # G1/G1-2: 转弯扫掠约束的精确线性形式。
            #   swept = sqrt((R+W)^2 + (L/2)^2) - R <= C
            #   ⟺  L <= 2*sqrt((C+R)^2 - (R+W)^2)     （C 为通道宽或车辆能力）
            # 其中 L = 装载卷长之和 + 车身长，随成员布尔线性；W 取候选成员的
            # 最大宽（包络，保守方向：只会更严，不会放行回放要拒的解）。
            # 旧实现按"至多 2 卷包络"取 L，3 卷以上的长卷组合会被低估（回放
            # 用实际装载总长），已改为随成员线性的精确上界。
            R = ins.get('turn_radius', 0)
            env_w = max((self.coil[c]['j']['width'] for c, _ in members), default=1)
            body = ins.get('body_length', 2)
            load_len_mm = sum(int(round(self.coil[c]['j']['length'] * 1000)) * mv
                              for c, mv in members)
            body_mm = int(round(body * 1000))
            R_mm = int(round(R * 1000))
            env_w_mm = int(round(env_w * 1000))

            def _sweep_cap_mm(cap_m):
                """给定扫掠上限 C（米），返回 L 的上限（毫米）。"""
                cap_mm = int(round(float(cap_m) * 1000))
                inner = (cap_mm + R_mm) ** 2 - (R_mm + env_w_mm) ** 2
                return int(2 * (max(0, inner) ** 0.5))
            for av, v in tr['vehicles']:
                cap = _sweep_cap_mm(v.get('turn_capability', 0))
                m.Add(load_len_mm + body_mm <= cap + (1 - av) * 10 ** 9)
            if 'corridor_width' in ins:
                cap = _sweep_cap_mm(ins['corridor_width'])
                m.Add(load_len_mm + body_mm <= cap + (1 - tr['used']) * 10 ** 9)
            # A2: 载重 <= 选定车辆额定载重（每用车间恰一个 av==1）
            m.Add(sum(self.coil[c]['j']['mass'] * mv for c, mv in members)
                  <= sum(v['max_load'] * av for av, v in tr['vehicles']))
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    ca, mva = members[a]
                    cb, mvb = members[b]
                    if self.coil[ca]['j']['mixing_class'] != self.coil[cb]['j']['mixing_class']:
                        m.Add(mva + mvb <= 1)
                        # 混装等级不同 => 两卷永不同车 => "二维不重叠"恒真，无需
                        # 为该对建立分离析取：下面的分离约束以 [mvb, mva] 为守卫，
                        # 而上面的互斥已使该守卫永假，建了也不会生效。
                        continue
                    # Step 2: 同车间 => 同货台 => 配对不得在二维上重叠。
                    #
                    # 二维 AABB 非重叠是“沿 x 分离 或 沿 y 分离”的析取，两个轴
                    # 都要建模（2026-11-24 修正）。早先只写了 x 轴，于是任何
                    # “px 相同、py 错开”的合法排法（例如 c1(0,0) 与 c4(0,3)，
                    # 宽 4+2 已占满货台宽度）都会被判成不可行——而 replay 用
                    # layout_certificate 按两轴判定为 VALID。精确的旋转/斜置证书
                    # 仍在 replay_full 中逐车次复查。
                    #
                    # 非重叠 <=> sepX 或 sepY，其中 sepX 又可取两个方向。
                    A = self.coil[ca]
                    B = self.coil[cb]
                    sep_x = m.NewBoolVar(f'{ca}/{cb}:sepx')
                    sep_y = m.NewBoolVar(f'{ca}/{cb}:sepy')
                    # 同车次内必然共存：非重叠必须成立（不需要 no_ov 中介）
                    m.AddBoolOr([sep_x, sep_y]).OnlyEnforceIf([mvb, mva])
                    guard = [mvb, mva]
                    # x 方向分离：A 在 B 左侧，或 B 在 A 左侧
                    x_left = m.NewBoolVar(f'{ca}/{cb}:xleft')
                    m.Add(A['px'] + A['j']['width'] <= B['px']).OnlyEnforceIf(guard + [sep_x, x_left])
                    m.Add(B['px'] + B['j']['width'] <= A['px']).OnlyEnforceIf(guard + [sep_x, x_left.Not()])
                    # y 方向分离：A 在 B 下侧，或 B 在 A 下侧
                    y_below = m.NewBoolVar(f'{ca}/{cb}:ybelow')
                    m.Add(A['py'] + A['j']['length'] <= B['py']).OnlyEnforceIf(guard + [sep_y, y_below])
                    m.Add(B['py'] + B['j']['length'] <= A['py']).OnlyEnforceIf(guard + [sep_y, y_below.Not()])
        outlet_ivs, inlet_ivs, buf_ivs = defaultdict(list), defaultdict(list), []
        for c in coils:
            cc = self.coil[c]
            m.Add(sum(cc['member'][ti] for ti in gp_idx) == cc['new'] - cc['buf'])   # 直接新卷 -> G->P
            m.Add(sum(cc['member'][ti] for ti in bp_idx) == cc['buf'] + sum(cc['uses'].values()))  # 缓存第二腿 + 库存
            m.Add(sum(cc['member'][ti] for ti in gb_idx) == cc['buf'])               # 缓存 -> G->B 预移
            rel = next(o['release'] for o in ins['orders'] if o['id'] == cc['j']['order'])
            m.Add(cc['LSc'] >= rel)
            # F3: 加工不得早于订单释放（C3/C13 链头）。
            for g, pres, s_, f_ in cc['proc_choices']:
                m.Add(s_ >= rel).OnlyEnforceIf(pres)
            # D (Step 1): t0 = max(release, machine_complete)。pe_eff = 新卷取 proc_end
            # 否则取 release，从而 t0 被精确钉死（U3 里的 -t0 无法做目标套利）。
            pe_eff = self.new_var(c + ':pe_eff')
            m.Add(pe_eff == cc['proc_end']).OnlyEnforceIf(cc['new'])
            m.Add(pe_eff == rel).OnlyEnforceIf(cc['new'].Not())
            t0 = self.new_var(c + ':t0')
            m.AddMaxEquality(t0, [rel, pe_eff])
            cc['t0'], cc['release'] = t0, rel
            # 生产先于首次 G 装载：直接新卷用 LSc(G->P)，缓存用 gbLS(G->B)
            m.Add(cc['proc_end'] <= cc['LSc']).OnlyEnforceIf([cc['new'], cc['buf'].Not()])
            m.Add(cc['proc_end'] <= cc['gbLS']).OnlyEnforceIf(cc['buf'])
            m.Add(cc['gbLS'] >= rel).OnlyEnforceIf(cc['buf'])
            m.Add(cc['pack_start'] >= cc['UEc'])
            # 缓存存储 [gbUE, LSc) 在 B；第二腿只在到达后装载
            m.Add(cc['LSc'] >= cc['gbUE']).OnlyEnforceIf(cc['buf'])
            bsz = self.new_var(c + ':bsz')
            m.Add(bsz == cc['LSc'] - cc['gbUE'])
            buf_ivs.append(m.NewOptionalIntervalVar(cc['gbUE'], bsz, cc['LSc'], cc['buf'], c + ':bufstay'))
            # A4 delta 直接交接（仅直接新卷）：装载 == 加工结束
            m.Add(cc['LSc'] == cc['proc_end']).OnlyEnforceIf(cc['delta'])
            # A4 出口 [F, 首次 G 装载)：首次 G 装载 = 缓存则 gbLS 否则 LSc
            gload = self.new_var(c + ':gload')
            m.Add(gload == cc['gbLS']).OnlyEnforceIf(cc['buf'])
            m.Add(gload == cc['LSc']).OnlyEnforceIf(cc['buf'].Not())
            occ = m.NewBoolVar(c + ':occ')
            m.Add(occ <= cc['new'])
            m.Add(occ + cc['delta'] <= 1)
            m.Add(occ >= cc['new'] - cc['delta'])
            osz = self.new_var(c + ':osz2')
            m.Add(osz == gload - cc['proc_end'])
            outlet_ivs['G'].append(m.NewOptionalIntervalVar(cc['proc_end'], osz, gload, occ, c + ':outIv'))
            # A4 入口 [UEc(交付 P 卸载), pack_start) 每个钢卷
            isz = self.new_var(c + ':isz')
            m.Add(isz == cc['pack_start'] - cc['UEc'])
            inlet_ivs['P'].append(m.NewIntervalVar(cc['UEc'], isz, cc['pack_start'], c + ':inIv'))
            # D: 因果 U3 层。出口停靠驻留 oh（仅新卷）；入口停靠等待 iw（全部）。
            oh = self.new_var(c + ':oh')
            m.Add(oh == gload - cc['proc_end']).OnlyEnforceIf(cc['new'])
            m.Add(oh == 0).OnlyEnforceIf(cc['new'].Not())
            cc['gload'], cc['oh'], cc['iw'] = gload, oh, isz
        self._buf_extra = buf_ivs  # 在 _buffer 中并入共享缓存 cumulative
        if not self.is_relaxed('capacity'):
            for node, ivs in outlet_ivs.items():
                m.AddCumulative(ivs, [1] * len(ivs), ins['outlet_capacity'].get(node, len(ivs)))
            for node, ivs in inlet_ivs.items():
                m.AddCumulative(ivs, [1] * len(ivs), ins['inlet_capacity'].get(node, len(ivs)))
        if not self.is_relaxed('sequencing'):
            for mc, items in proc_items.items():
                sequence_machine(m, ins, mc, items, 'G')
            for mc, items in pack_items.items():
                sequence_machine(m, ins, mc, items, 'P')
        self._buffer()
        self._circuit(park, resources)   # 终端停车 + 空车腿在弧上的道路占用
        # cumulative/no-overlap 在 _circuit 之后加入，以便包含终端停车与空车腿
        if not self.is_relaxed('capacity'):
            for ivs in resources.values():
                m.AddNoOverlap(ivs)
            for node, ivs in park.items():
                m.AddCumulative(ivs, [1] * len(ivs),
                                ins['parking_capacity'].get(node, len(ins['vehicles'])))
            if 'dock_capacity' in ins:   # 有限装卸泊位；缺失 -> NOT_ASSESSED，不静默当 0/inf
                for node, ivs in dock.items():
                    m.AddCumulative(ivs, [1] * len(ivs),
                                    ins['dock_capacity'].get(node, len(ins['vehicles'])))
        # Step 3: P 接货队列。有限泊位在 UE 之后服务每个卸载 reception_time。容量 0
        # 意味着立即交接（此时 reception_time 必须为 0）。
        if 'reception_capacity' in ins and self._recept and not self.is_relaxed('capacity'):
            m.AddCumulative(self._recept, [1] * len(self._recept), ins['reception_capacity'])
        self._finalize()

    def _buffer(self):
        m, ins = self.cp_model, self.instance
        buf = []
        for s in ins['inventory_pool']:
            users = self.stock_users.get(s['id'], [])
            unused = m.NewBoolVar(f"{s['id']}:unused")
            m.Add(unused + sum(u for u, _ in users) == 1)
            buf.append(m.NewOptionalIntervalVar(0, self.U, self.U, unused, f"{s['id']}:U"))
            for u, c in users:
                buf.append(m.NewOptionalIntervalVar(0, self.coil[c]['LSc'], self.coil[c]['LSc'],
                                                    u, f"{s['id']}:{c}"))
        for users in self.stock_users.values():
            m.Add(sum(u for u, _ in users) <= 1)
        buf += getattr(self, '_buf_extra', [])  # 缓存的新产存储共享 B 容量
        if buf and not self.is_relaxed('capacity'):
            m.AddCumulative(buf, [1] * len(buf), ins['buffer']['capacity'])

    def _circuit(self, park, resources):
        """车辆行程：每辆车一条**开放链**（不强制回到出发点）。

        语义必须与 ``verification/replays.py`` 一致。replay 对每辆车的判定是
        纯序列的：按装载时刻排序后逐对检查「共址/换位 + 跟驰下界」，**从不要求
        车辆回到出发节点**——车辆跑完停在终点直到 U 是合法排班。原版用
        ``AddCircuit``（VRP 标准写法）强制每辆车闭环，于是「跑完停在 P」这种
        replay 完全接受的解在 CP 里无法闭合，被误判为不可行。

        因此这里改为每辆车一条独立的有向链：
          * 节点空间按车分配（第 v 辆车占 [v*n+1, v*n+n]），不与别的车辆混用；
          * 每条已用腿恰有一条入边与一条出边；首腿的入边来自该车的“退役节点”，
            末腿的出边回到该节点；未出车时只剩退役节点的自环；
          * 链边 pred(i,j) 只在该车两条腿都被使用时为真，并要求 LS(i) <= LS(j)
            与「i 非末腿」。LS 严格单调保证不可能出现子回路；
          * 跟驰下界**只加在相邻对**（pred(i,j) 为真），不给所有有序对都加——
            那样会把「中间还夹着一条腿」的两条腿也约束上，凭空抬高下界。

        T_move 计价与 replay 完全一致：车场->首腿一次、相邻两腿换址一次、
        每条真实空车腿都计，包括真实的闭合行驶。
        """
        m, ins = self.cp_model, self.instance
        alltrips = self.gtrips + self.btrips + self.gbtrips
        self._empty = []
        body = ins.get('body_length', 0)
        gap = ins.get('safe_gap', 0)
        n = len(alltrips)
        # C12: 车辆维护日历。车辆在其维护窗口内不得处于车次上；车次可绕行安排。
        veh_maint = ins.get('vehicle_maintenance', {})
        for v in ins['vehicles']:
            for a, b in veh_maint.get(v['id'], []):
                for tr in alltrips:
                    av = next(a2 for a2, vv in tr['vehicles'] if vv['id'] == v['id'])
                    mb = m.NewBoolVar(f"{v['id']}:mbefore:{a}:{tr['used'].name}")
                    ma = m.NewBoolVar(f"{v['id']}:mafter:{a}:{tr['used'].name}")
                    m.AddBoolOr([mb, ma, av.Not()])
                    m.Add(tr['UE'] <= a).OnlyEnforceIf(mb)
                    m.Add(tr['LS'] >= b).OnlyEnforceIf(ma)
        for vi, v in enumerate(ins['vehicles']):
            vid = v['id']
            entries = [(ti, next(a for a, vv in tr['vehicles'] if vv['id'] == vid), tr)
                       for ti, tr in enumerate(alltrips)]
            used_sum = sum(a for _, a, _ in entries)
            retired = m.NewBoolVar(f"{vid}:retired")
            m.Add(used_sum == 0).OnlyEnforceIf(retired)
            m.Add(used_sum >= 1).OnlyEnforceIf(retired.Not())
            first, last, pred = {}, {}, {}
            # 本车节点编号：0 = 退役节点，k+1 = 第 k 条候选腿。
            # add_circuit 的节点空间按每次调用独立，但同一次调用内必须是密集的
            # 0..N-1，且每个节点恰有一条入弧与一条出弧——因此**必须**为每个节点
            # 给一条自环（未选用时走自环），不能只用二分完全弧集，否则节点会有
            # 多条入弧、直接判不可行。
            base = 0
            arcs = [(0, 0, retired)]
            for k, (ti, av, tr) in enumerate(entries):
                arcs.append((k + 1, k + 1, av.Not()))
                first[k] = m.NewBoolVar(f"{vid}:first:{ti + 1}")
                last[k] = m.NewBoolVar(f"{vid}:last:{ti + 1}")
                m.AddImplication(first[k], av)
                m.AddImplication(last[k], av)
            for k, (ti, av, tr) in enumerate(entries):
                for k2, (tj, av2, tr2) in enumerate(entries):
                    if k == k2:
                        continue
                    pr = m.NewBoolVar(f"{vid}:pred:{ti + 1}:{tj + 1}")
                    pred[(k, k2)] = pr
                    m.AddImplication(pr, av)
                    m.AddImplication(pr, av2)
                    m.AddImplication(pr, last[k].Not())
                    m.AddImplication(pr, first[k2].Not())
                    m.Add(tr['LS'] <= tr2['LS']).OnlyEnforceIf(pr)
                    # 相邻对的跟驰下界（只对 pred 成立的一对加）
                    if tr['dest'] != tr2['origin']:
                        er = route_template2(tr['dest'], tr2['origin'])
                        m.Add(tr2['LS'] >= tr['UE'] + er['duration'] + body + gap).OnlyEnforceIf(pr)
                        self._empty.append((pr, er['duration']))
                        for seg in er['path']:
                            resources[seg['resource']].append(m.NewOptionalFixedSizeIntervalVar(
                                tr['UE'] + seg['offset'], seg['duration'], pr,
                                f"{vid}:empty:{ti + 1}:{tj + 1}:{seg['resource']}"))
                    else:
                        m.Add(tr2['LS'] >= tr['UE'] + body + gap).OnlyEnforceIf(pr)
            # 每个节点恰一入一出：退役节点 0，腿 k+1
            for k, (ti, av, tr) in enumerate(entries):
                others_out = [pred[(k, k2)] for k2 in range(len(entries)) if k2 != k]
                others_in = [pred[(k2, k)] for k2 in range(len(entries)) if k2 != k]
                m.Add(sum(others_in) + first[k] == av)
                m.Add(sum(others_out) + last[k] == av)
                arcs.append((base, k + 1, first[k]))
                arcs.append((k + 1, base, last[k]))
            for (k, k2), pr in pred.items():
                arcs.append((k + 1, k2 + 1, pr))
            m.AddCircuit(arcs)
            # 首腿/末腿相关的时序、停车与道路占用
            for k, (ti, av, tr) in enumerate(entries):
                f, l = first[k], last[k]
                m.Add(tr['LS'] >= reposition_cost(v['initial'], tr['origin'])).OnlyEnforceIf(f)
                if v['initial'] != tr['origin']:
                    dr = route_template2(v['initial'], tr['origin'])
                    # 首腿下界必须与 replay 同口径。replay（replays.py）只检查
                    #   ls >= reposition_cost(vinit[vid], org)          # = 3
                    # 早先这里写成 dr['duration'] + body + gap（= 3+4+2 = 9），
                    # 等于凭空多要求 6 个 tick。实测 seed0：同一趟 B→P 给 V1
                    # （初始 G）时 unload_end<=45 不可行、>=50 才可行，而给 V0
                    # （初始 B）任意值均可——最小冲突集正是这一项。空车腿的
                    # 真实行驶时长仍通过道路资源占用体现，不需要额外的 body+gap。
                    m.Add(tr['LS'] >= reposition_cost(v['initial'], tr['origin'])).OnlyEnforceIf(f)
                    self._empty.append((f, dr['duration']))
                    for seg in dr['path']:
                        resources[seg['resource']].append(m.NewOptionalFixedSizeIntervalVar(
                            seg['offset'], seg['duration'], f,
                            f"{vid}:depot:{ti + 1}:{seg['resource']}"))
                # G1-2: 道路维护逐段封锁车体
                trip_route = next(r for r in ins['routes'].values()
                                  if r['source'] == tr['origin'] and r['destination'] == tr['dest'])
                for (ra, rb) in ins.get('road_maintenance', {}).get('all', []):
                    for seg in trip_route['path']:
                        rmb = m.NewBoolVar(f"{vid}:rmb:{ra}:{ti}:{seg['offset']}")
                        rma = m.NewBoolVar(f"{vid}:rma:{ra}:{ti}:{seg['offset']}")
                        m.AddBoolOr([rmb, rma, av.Not()])
                        m.Add(tr['D'] + seg['offset'] + seg['duration'] + body <= ra).OnlyEnforceIf(rmb)
                        m.Add(tr['D'] + seg['offset'] - body >= rb).OnlyEnforceIf(rma)
                # G1-3: 起点空闲停车
                dep_need = reposition_cost(v['initial'], tr['origin'])
                psz = self.new_var(f"{vid}:idle:{ti + 1}")
                m.Add(psz + dep_need <= tr['LS']).OnlyEnforceIf(f)
                m.Add(psz >= tr['LS'] - dep_need - 1).OnlyEnforceIf(f)
                park[v['initial']].append(
                    m.NewOptionalIntervalVar(0, psz, tr['LS'], f, f"{vid}:idlepark:{ti + 1}"))
                # 终端停车：最后一个车次之后车辆占用 dest 直到 U
                tsz = self.new_var(f"{vid}:term:{ti + 1}")
                m.Add(tsz == self.U - tr['UE'])
                park[tr['dest']].append(
                    m.NewOptionalIntervalVar(tr['UE'], tsz, self.U, l, f"{vid}:termpark:{ti + 1}"))

    def _finalize(self):
        m, ins, H = self.cp_model, self.instance, self.instance['H']
        self.completed, pen = [], []
        for o in ins['orders']:
            c = self.new_var(o['id'] + ':comp')
            m.AddMaxEquality(c, [self.coil[j]['pack_end'] for j in o['jobs']])  # A1: 取所有钢卷最大
            q = m.NewBoolVar(o['id'] + ':q')
            m.Add(c <= H).OnlyEnforceIf(q)
            m.Add(c >= H + 1).OnlyEnforceIf(q.Not())
            cap = self.new_var(o['id'] + ':cap', hi=H)
            m.AddMinEquality(cap, [c, H])
            tard = self.new_var(o['id'] + ':T', hi=H)
            m.AddMaxEquality(tard, [0, cap - o['due']])
            self.completed.append(q)
            pen.append(o['weight'] * (tard + ins['kappa'] * (1 - q)))
        U1 = sum(1 - q for q in self.completed)
        U2 = sum(pen)
        dur = self.instance['routes']['G']['duration']
        alltrips = self.gtrips + self.btrips + self.gbtrips
        # F2: 目标中的因果分层第三级。每个钢卷的分层是钉到分层最早可行分解的 CP
        # 变量：
        #   W_machine = t0 - release                       (B_machine, 含 GA/GB 维护)
        #   W_vehicle = start - t0                         (车辆耦合/空车腿)
        #   base      = 各腿的 (1+行驶+1)                   (不可约移动, 装+卸)
        #   W_traffic = 超过就绪时刻的出发驻留             (道路层反事实)
        #   W_dock    = 出口驻留 + 入口等待                 (泊位/接货层)
        #   W_resid   = UEc - t2c                          (松弛, >= 0 可行性)
        # G1-1: 目标就是因果分层和，不是经过时间代理。每层是独立 CP 变量，钉到其
        # 反事实定义（见下）。恒等式（回放逐卷检查）：
        #   UEc - t0 == W_vehicle + base + W_traffic + W_dock + W_resid
        self.u3_empty = sum(b * d for b, d in self._empty)
        route_dur = {(r['source'], r['destination']): r['duration']
                     for r in ins['routes'].values()}
        self.u3_loaded = sum(tr['used'] * route_dur[(tr['origin'], tr['dest'])]
                             for tr in alltrips)
        self.u3_move = self.u3_empty + self.u3_loaded
        self.u3_layers = {}
        wm_sum, wv_sum, wtr_sum, wdk_sum = [], [], [], []
        for c in self.coil:
            cc = self.coil[c]
            alltrips_f = self.gtrips + self.btrips + self.gbtrips
            wtr = self.new_var(c + ':wtr')
            wdk = self.new_var(c + ':wdk')
            m.Add(wdk == cc['oh'] + cc['iw'])
            # 钢卷所有腿上的出发驻留：wtr = 各腿 hold_lit * hold 之和，其中 hold_lit
            # 是成员字面量。缓存卷有两次成员，两次都贡献（单次钉死会在两次驻留不同
            # 时矛盾）。
            alltrips_f = self.gtrips + self.btrips + self.gbtrips
            hold_terms = []
            for ti, mv in self.coil[c]['member'].items():
                tr = alltrips_f[ti]
                hold = self.new_var(f'{c}:hold{ti}')
                m.Add(hold == tr['D'] - tr['LE'])
                prod = m.NewIntVar(0, self.U, f'{c}:holdprod{ti}')
                m.AddMultiplicationEquality(prod, [hold, mv])
                hold_terms.append(prod)
            m.Add(wtr == sum(hold_terms))
            # W_machine 与 W_vehicle：t0 = release + W_machine，车辆下界（车场换位 +
            # 先前腿的弧下界）把门推迟到 t0 之后。门槽位精确分解：
            #   gload - t0 == wv + oh（车辆耦合 + 出口驻留）。
            # 出发驻留 wtr 与入口等待 iw 都发生在首次装载之后，不属于 gate，故不
            # 参与本恒等式；无自由残差（自由残差会让求解器逃避因果分解，被规模
            # 回放抓到）。
            wm = self.new_var(c + ':wm')
            m.Add(wm == cc['t0'] - cc['release'])
            wv = self.new_var(c + ':wv')
            base_wait = self.new_var(c + ':bw')
            m.Add(base_wait == cc['gload'] - cc['t0'])
            m.Add(base_wait == wv + cc['oh'])
            self.u3_layers[c] = {'wtr': wtr, 'wdk': wdk, 'wm': wm, 'wv': wv}
            wm_sum.append(wm)
            wv_sum.append(wv)
            wtr_sum.append(wtr)
            wdk_sum.append(wdk)
        self.u3_wm = sum(wm_sum)
        self.u3_wv = sum(wv_sum)
        self.u3_wtr = sum(wtr_sum)
        self.u3_wdk = sum(wdk_sum)
        # 原始 MODEL.md U3，目标中的四项：
        #   U3 = W_traffic + W_dock + B_machine + T_move
        # B_machine = F-E（加工后机器驻留），不是 t0-release。T_move = 空车移动 +
        # 装载移动（在此有限模板类里，转弯原子已并入路线时长）。夹取 [0,H]；无自由
        # 残差。
        self.u3_bm = sum(self.coil[c]['bmachine'] for c in self.coil)
        u3_raw = self.u3_move + self.u3_wtr + self.u3_wdk + self.u3_bm
        self.u3_clamped = self.new_var('u3:clamped', hi=H)
        m.AddMinEquality(self.u3_clamped, [u3_raw, H])
        U3 = self.u3_clamped
        # 字典序标量化的系数只有一个来源（lexical_scalar）；模型的 CP 目标与
        # scalar_objective 都用它，避免两套 B 不一致把合法解判成越界。
        self.B, self.A = lexical_scalar(ins)
        # 分阶段字典序求解需要单独访问三层（标量化目标会毁掉 CP 的界）。
        self.U1_expr, self.U2_expr, self.U3_expr = U1, U2, U3
        self.objective_expr = self.A * U1 + self.B * U2 + U3
        m.Minimize(self.objective_expr)

    def minimize_tier(self, tier):
        """把目标换成单个分层（1/2/3），用于分阶段字典序求解。"""
        expr = {1: self.U1_expr, 2: self.U2_expr, 3: self.U3_expr}[tier]
        self.cp_model.Minimize(expr)
        return expr

    def add_tier_bound(self, tier, value):
        """阶段间固定：上一层不超过已求得的值。"""
        expr = {1: self.U1_expr, 2: self.U2_expr, 3: self.U3_expr}[tier]
        self.cp_model.Add(expr <= int(value))

    def add_objective_cut(self, upper_bound):
        """用已获合法解的目标值剪掉更差的搜索空间（不改变最优性）。"""
        if not hasattr(self, 'objective_expr'):
            raise RuntimeError('objective is not finalized yet')
        self.cp_model.Add(self.objective_expr <= int(upper_bound))

    def add_trip_cap(self, limit):
        """限制已用车次总数；用于 incumbent 引导的受限可行性搜索。

        这是搜索域限制，不保证最优性；调用方必须把结果标记为 restricted。
        """
        alltrips = self.gtrips + self.btrips + self.gbtrips
        self.cp_model.Add(sum(t['used'] for t in alltrips) <= int(limit))

    def add_solution_hints(self, sol):
        """把一条已通过回放的 heuristic 解映射成 CP 变量的软提示。

        提示不改变可行域；它只把源选择、机器、车次成员和时序固定在一条已知
        合法解的附近，帮助 CP-SAT 更快拿到首个可行解。
        """
        m = self.cp_model
        alltrips = self.gtrips + self.btrips + self.gbtrips
        htrips = {t['id']: t for t in sol['trips']}
        groups = {('G', 'P'): self.gtrips, ('B', 'P'): self.btrips,
                  ('G', 'B'): self.gbtrips}
        mapping, trip_index = {}, {id(tr): ti for ti, tr in enumerate(alltrips)}
        for key, cptrips in groups.items():
            hs = sorted([t for t in sol['trips']
                         if (t['origin'], t['dest']) == key],
                        key=lambda t: (t['load'], t['id']))
            for tr, h in zip(cptrips, hs):
                mapping[h['id']] = tr
                m.AddHint(tr['used'], 1)
                m.AddHint(tr['LS'], int(h['load']))
                m.AddHint(tr['LE'], int(h['load']) + 1)
                m.AddHint(tr['D'], int(h['depart']))
                m.AddHint(tr['A'], int(h['arrive']))
                m.AddHint(tr['UE'], int(h['unload_end']))
                for av, vehicle in tr['vehicles']:
                    m.AddHint(av, int(vehicle['id'] == h['vehicle']))
            for tr in cptrips[len(hs):]:
                m.AddHint(tr['used'], 0)

        hinted_coils = {ti: set() for ti in trip_index.values()}
        for h in sol['trips']:
            tr = mapping.get(h['id'])
            if tr is None:
                continue
            hinted_coils[trip_index[id(tr)]].update(h['coils'])
        for ti, tr in enumerate(alltrips):
            for cid, mv in tr['members']:
                m.AddHint(mv, int(cid in hinted_coils[ti]))

        for jid, c in self.coil.items():
            h = sol['jobs'][jid]
            m.AddHint(c['new'], int(h['new']))
            m.AddHint(c['delta'], int(h['delta']))
            m.AddHint(c['buf'], int(h['buf']))
            for sid, use in c['uses'].items():
                m.AddHint(use, int(h['stock'] == sid))
            for g, pres, start, end in c['proc_choices']:
                chosen = h['new'] and h['proc_machine'] == g
                m.AddHint(pres, int(chosen))
                if chosen:
                    m.AddHint(start, int(h['processing'][0]))
                    m.AddHint(end, int(h['processing'][1]))
            for p, pres, start, end in c['pack_choices']:
                chosen = h['pack_machine'] == p
                m.AddHint(pres, int(chosen))
                if chosen:
                    m.AddHint(start, int(h['packaging'][0]))
                    m.AddHint(end, int(h['packaging'][1]))
            delivery = mapping.get(h['trip'])
            if delivery is not None:
                m.AddHint(c['LSc'], int(htrips[h['trip']]['load']))
                m.AddHint(c['UEc'], int(htrips[h['trip']]['unload_end']))
            if h.get('premove') is not None:
                premove = mapping.get(h['premove'])
                if premove is not None:
                    m.AddHint(c['gbLS'], int(htrips[h['premove']]['load']))
                    m.AddHint(c['gbUE'], int(htrips[h['premove']]['unload_end']))

    def extract(self, solver):
        val = solver.Value
        alltrips = self.gtrips + self.btrips + self.gbtrips
        data_j = {j['id']: j for j in self.instance['jobs']}
        jobs, trips = {}, []
        for ti, tr in enumerate(alltrips):
            if not val(tr['used']):
                continue
            trips.append({'id': ti, 'origin': tr['origin'], 'dest': tr['dest'],
                          'coils': [c for c, mv in tr['members'] if val(mv)],
                          'vehicle': next(v['id'] for a, v in tr['vehicles'] if val(a)),
                          'load': val(tr['LS']), 'depart': val(tr['D']),
                          'arrive': val(tr['A']), 'unload_end': val(tr['UE'])})
        for t in trips:   # Step 2: 每个车次的布局见证，供证书回放
            items = [{'mass': data_j[c]['mass'], 'width': data_j[c]['width'],
                      'length': data_j[c]['length'], 'mixing_class': data_j[c]['mixing_class']}
                     for c in t['coils']]
            t['layout'] = {'items': items,
                           'placements': [(val(self.coil[c]['px']), val(self.coil[c]['py']))
                                          for c in t['coils']],
                           'orientations': [val(self.coil[c]['theta']) for c in t['coils']]}
        for jid, c in self.coil.items():
            new = bool(val(c['new']))
            buf = bool(val(c['buf']))
            proc, pm = None, None
            if new:
                g, _, s_, f_ = next(x for x in c['proc_choices'] if val(x[1]))
                pm, proc = g, [val(s_), val(f_)]
            pg, _, pps, ppc = next(x for x in c['pack_choices'] if val(x[1]))
            deliv = next(ti for ti, mv in c['member'].items()
                         if val(mv) and alltrips[ti]['dest'] == 'P')
            premove = next((ti for ti, mv in c['member'].items()
                            if val(mv) and alltrips[ti]['dest'] == 'B'), None)
            jobs[jid] = {'new': new, 'buf': buf, 'product': c['j']['product'],
                         'delta': bool(val(c['delta'])),
                         'stock': None if new else next(s for s, u in c['uses'].items() if val(u)),
                         'proc_machine': pm, 'processing': proc, 'pack_machine': pg,
                         'packaging': [val(pps), val(ppc)], 'trip': deliv, 'premove': premove,
                         't0': val(c['t0'])}
        u3 = {'T_move': val(self.u3_empty) + val(self.u3_loaded),
              'W_machine': val(self.u3_wm), 'W_vehicle': val(self.u3_wv),
              'W_traffic': val(self.u3_wtr), 'W_dock': val(self.u3_wdk),
              'B_machine': val(self.u3_bm),
              'clamped_total': val(self.u3_clamped)}
        u3['total'] = (u3['T_move'] + u3['W_traffic'] + u3['W_dock']
                       + u3['B_machine'])
        u3['layers'] = {c: {'wtr': val(d['wtr']), 'wdk': val(d['wdk']),
                            'wm': val(d['wm']), 'wv': val(d['wv'])}
                        for c, d in self.u3_layers.items()}
        return {'jobs': jobs, 'trips': trips, 'completed': sum(val(q) for q in self.completed),
                'u3': u3, 'scalar': int(solver.ObjectiveValue())}

    def _warm_start(self):
        """贪心热启动：给源匹配/路由模式/机器分配与粗略起止时刻上软 hint。

        镀锌与包装各用 least-loaded 贪心分配并顺延起止时刻；所有 hint 都是软的，
        CP-SAT 仅当起点使用，与硬约束（维护、换型、运输耦合等）冲突时自动忽略，
        因此贪心无需保证全局可行。它把「选哪台机器/走哪个源」的组合分支固定住，
        让求解器专注在时序与运输上，显著加快首个可行解的产出。
        """
        m = self.cp_model
        U = self.U

        def clamp(v):
            return max(0, min(U, int(v)))

        galv_load = {g: 0 for c in self.coil.values() for g, *_ in c['proc_choices']}
        pack_load = {p: 0 for c in self.coil.values() for p, *_ in c['pack_choices']}
        ready = {}
        for jid, c in self.coil.items():
            j = c['j']
            if j.get('initial_stock_id'):
                m.AddHint(c['new'], 0)
                for sid, u in c['uses'].items():
                    m.AddHint(u, 1 if sid == j['initial_stock_id'] else 0)
                m.AddHint(c['delta'], 0)
                m.AddHint(c['buf'], 0)
                ready[jid] = 0
            else:
                m.AddHint(c['new'], 1)
                for u in c['uses'].values():
                    m.AddHint(u, 0)
                m.AddHint(c['delta'], 1)
                m.AddHint(c['buf'], 0)
                g = min(galv_load, key=galv_load.get)
                d = j['processing_by_machine'][g]
                s = galv_load[g]
                galv_load[g] = s + d
                ready[jid] = s + d + 8  # G->P 路线时长
                for gm, pres, sv, fv in c['proc_choices']:
                    m.AddHint(pres, 1 if gm == g else 0)
                    if gm == g:
                        m.AddHint(sv, clamp(s))
                        m.AddHint(fv, clamp(s + d))
        for jid, c in self.coil.items():
            p = min(pack_load, key=pack_load.get)
            d = c['j']['packaging_by_packager'][p]
            s = max(pack_load[p], ready[jid])
            pack_load[p] = s + d
            for pm, pres, sv, fv in c['pack_choices']:
                m.AddHint(pres, 1 if pm == p else 0)
                if pm == p:
                    m.AddHint(sv, clamp(s))
                    m.AddHint(fv, clamp(s + d))

    def solve(self, limit=25.0, workers=1, seed=0, warm_start=False,
              objective_cap=None, trip_cap=None, hint_solution=None):
        if objective_cap is not None:
            self.add_objective_cut(objective_cap)
        if trip_cap is not None:
            self.add_trip_cap(trip_cap)
        if hint_solution is not None:
            self.add_solution_hints(hint_solution)
        elif warm_start:
            self._warm_start()
        status, solver = solve(self.cp_model, limit, seed=seed, workers=workers)
        name = solver.StatusName(status)
        sol = self.extract(solver) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
        return name, sol, solver


def _scalar_factor(ins):
    """U2 的严格整数上界 Pmax = sum_o omega_o (H + kappa_o)。

    每个订单的 U2 分量是整数 tardiness 与未完成罚之和，逐项相加即得严格上界；
    各分量均为整数，故 U2 <= Pmax。
    """
    return max(1, sum(o['weight'] * (ins['H'] + ins['kappa'])
                      for o in ins['orders']))


def lexical_scalar(ins):
    """返回 (B, A)，使 F = A*U1 + B*U2 + U3 与字典序 (U1, U2, U3) 严格同序。

    与论文 Proposition "Exact Invertible Lexicographic Scalarization" 一致：
        B = H + 2                 (因 U3 <= H < B)
        A = (Pmax + 1) * B        (因 U2 <= Pmax < Pmax + 1)
    于是 A*U1 任何单位变化都压过 B*U2 + U3 的全部可能取值，混合进制可唯一还原：
        U1 = F // A,  U2 = (F % A) // B,  U3 = (F % A) % B

    单一真相来源：FullModel._finalize 与 scalar_objective 都调用这里。
    """
    Pmax = _scalar_factor(ins)
    B = ins['H'] + 2
    return B, (Pmax + 1) * B


def scalar_objective(instance, sol):
    """按 _finalize 的字典序标量化计算一个合法解的目标值。

    仅用于给 CP 提供 incumbent 上界：sol 必须已通过 replay_full 或由同一模型
    抽取，否则不能作为合法上界使用。
    """
    H, kappa = instance['H'], instance['kappa']
    U1, U2 = 0, 0
    for order in instance['orders']:
        end = max(sol['jobs'][jid]['packaging'][1] for jid in order['jobs'])
        on_time = end <= H
        tard = max(0, min(end, H) - order['due'])
        U1 += 0 if on_time else 1
        U2 += order['weight'] * (tard + kappa * (0 if on_time else 1))
    u3 = sol.get('u3') or {}
    U3 = u3.get('clamped_total')
    if U3 is None:
        U3 = min(u3.get('total', 0), H)
    B, A = lexical_scalar(instance)
    return A * U1 + B * U2 + U3

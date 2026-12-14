"""Run on a compact results folder, after all successful rounds are present."""
from summarize import *
data=collect()
choose=read(root/'selection.json')
order=['P','A']+choose['scheduling']+['G','P+','F','P8']
s=[k+'.1' for k in order]
q=choose['repeat']
def compare(k):return read(runs/k/'comparison.json')
def rnd(k):return [data[k+'.'+str(i)] for i in (1,2,3)]
def speed(k):return [r['tps'] for r in rnd(k)]
def mid(k):return median(speed(k))
def control(k):return {'G':'P+','F':'P8'}.get(k,'P')
def ref(k):return 'P' if k in ('P','P+','P8') else 'A'
def table(header,values):
    return '\n'.join(['|'+header+'|','|'+'---|'*(1+header.count('|'))]+['|'+'|'.join(map(str,line))+'|' for line in values])
def join(seq):return ' / '.join(map(str,seq))
def gain3(k,b):return join(gain(x,y) for x,y in zip(speed(k),speed(b)))
def diff(k,internal=False):
    a=compare(k)
    if internal:a=a.get('within_group',a.get('diagnostic_control'))
    return [k,a['reference'],a['token_diff'],a['route_diff'],str(a['earliest_token'] or '—')+'/'+str(a['earliest_route'] or '—'),a['token_delta'],a['right_to_wrong'],a['wrong_to_right']]
def perf(k):
    r=data[k]
    return [k,pair(r['initial']),r['active']['peak'],r['output'],t(r['seconds']),t(r['tps']),gain(r['tps'],data['A.1']['tps']),gain(r['tps'],data['P.1']['tps']),r['N'],pair(r['R']),pct(r['ratio']),r['correct'],pct(r['accuracy']),t(r['J1k'])]
def repeats(k):
    v=speed(k)
    base=ref(k)
    ctrl=control(k)
    return [k,join(map(t,v)),join(r['correct'] for r in rnd(k)),t(min(v))+'–'+t(max(v)),t(median(v)),gain3(k,base),gain(mid(k),mid(base)),ctrl,gain(mid(k),mid(ctrl)),t(median(r['J1k'] for r in rnd(k)))]
def fixed(k):
    r=data[k]
    return [k,pair(r['initial']),r['output'],r['N'],r['V'],r['again'],r['short'],pair(r['R']),t(r['seconds']),t(r['tps']),gain(r['tps'],data['P-replay.1' if '-replay' in k else 'A.replay']['tps'])]
def profile(k):
    d=runs/(k+'.profile_sync')
    h=read(d/'host.json')
    p=read(d/'kernels.json')
    assert p['dropped']==0 and h['event_wait_calls']>0
    return [k,str(h['first'])+'–'+str(h['last']),t(h['window_seconds'])]+[t(p['stage_pct'].get(i,0)) for i in ['small','large','router','sampling','other','marker']]+[t(p['gap_pct']),t(p['gap_gt1ms_pct']),h['event_wait_calls'],t(100*h['gpu_event_wait_seconds']/h['window_seconds'])]
def details(k):
    r=data[k]
    return [k,r['V'],r['again'],r['short'],r['maximum'],t(r['active']['mean']),r['active']['p50'],r['active']['p90'],r['pending_peak'],t(r['rows']['large']['mean']),r['forwards']['large'],t(r['positions']['large']['mean']),pair(r['pool_peak']),t(r['peak_mib']),t(r['gpu'])]
def dist(k):
    r=data[k]
    return [k,r['questions']]+[r['lengths'][j] for j in ('p10','median','p90','max')]+[pct(r['truncated']),r['actions'],r['never'],r['last_large']['median'],r['last_large']['p90'],r['classes']['first'],r['classes']['single'],r['classes'].get('multi',0)]
def capacity(k):
    for name,c in read(runs/k/'config.json')['pools'].items():
        yield [k,name,c['storage'].replace('torch.',''),c['bytes_per_block'],c['total'],c['reserved'],c['usable'],c['positions'],t(c['positions']/256),round(c['physical_gib'],4)]
def delay(k):
    r=data[k]
    return [k,r['blocked'].get('small.WAITING',0),r['blocked'].get('small.PREEMPTED',0),sum(v for j,v in r['blocked'].items() if j.startswith('large')),r['delay_episodes'],r['sum_delay_steps'],r['max_delay_steps'],r['fallback']]
def profile_note():
    name='R256'
    p=read(runs/'P.profile_sync'/'kernels.json')
    r=read(runs/(name+'.profile_sync')/'kernels.json')
    return '在该窗口，每千个有效输出的 GPU 内核毫秒数为 P %.0f，%s %.0f。后者中小模型前向 %.0f，大模型前向 %.0f，采样 %.0f，路由 %.0f。无计算内核区间分别是 %.0f、%.0f ms/千 token。'%(p['total_ms']*p['kernel_pct']*10/p['tokens'],name,r['total_ms']*r['kernel_pct']*10/r['tokens'],*[r['stage_ms'].get(j,0)*1000/r['tokens'] for j in ('small','large','sampling','router')],p['total_ms']*p['gap_pct']*10/p['tokens'],r['total_ms']*r['gap_pct']*10/r['tokens'])
def build():
    a=data['A.1']
    f=data['F.1']
    result=[]
    def line(text):result.append(text.strip())
    line(f"""# Qwen3 双模型 KV 抢占与吞吐实验

1. **先耗尽的是 0.6B 的 small 池。** 286 次驱逐都由 small 解码申请新页触发。释放前 small 余 0 块，large 还有 520–536 块。
2. **55 个请求共被抢 286 次，重复 231 次，短间隔 99 次。** A 复现了历史输出、前向位置与全部 427,980 个 8B 重算位置。历史记录没有逐次事件，无法证明每次受害顺序也一致。
3. **逐题复现 P 输出时，P 中位 {t(mid('P'))} tok/s，P+ 为 {t(mid('P+'))} tok/s，差距只有 {mid('P')-mid('P+'):.1f} tok/s，处于轮间波动范围。** 两者均为 182/256，建议保留较省显存的 P。固定 56 GiB 及 BF16 时，C 在双模型调度组的自然生成中最快，中位 {t(mid('C'))} tok/s，较 A {gain(mid('C'),mid('A'))}。与 A 逐题 token 和动作完全一致的调度变体只有 D0，首轮 {gain(data['D0.1']['tps'],a['tps'])}，单轮微小差异不确定。不能把改动轨迹后的成绩当作等质量提速。
4. **两池换 FP8 后，F 无重算仍比同精度 P8 慢 {abs((mid('F')/mid('P8')-1)*100):.2f}%**，中位差 {t(mid('P8')-mid('F'))} tok/s。F 对 P 的吞吐变化为 {gain(mid('F'),mid('P'))}，两者 KV 精度和正确率均有差别。该结果无法单独推断 BF16 消除重算的纯收益。""")
    line("""## 1　每次抢占从哪里来

|触发池和阶段|失败|逻辑抢占|受害请求|重复|间隔 <16|首次重算 small / large|后续重算 small / large|
|---|---:|---:|---:|---:|---:|---:|---:|
|small 解码|286|286|55|231|99|79,837 / 65,369|403,476 / 362,611|
|small 恢复尝试|7,403|0|0|0|0|0 / 0|0 / 0|
|small 首次准入|0|0|0|0|0|0 / 0|0 / 0|
|large 全阶段、其他|0|0|0|0|0|0 / 0|0 / 0|

A.diag 在第 1,370 步由请求 361 申请 1 块，small 已满，large 余 522。running 228，waiting 0，pending 75。FCFS 弹出队尾 511（题 9544），两个池各回收 54 块，已提交的 739 个输出保留，第 12,949 步恢复。失败请求和受害请求可不同。286 次均一对一关联，两个池各释放 30,344 块，全部恢复。29 次受害者正在等待 8B。单题最多 15 次。99 次短间隔事件贡献 155,470 / 126,751 个重复位置，已计入后续。7,403 次恢复分配失败只是等待队首重试，没有驱逐其他请求。每轮最终两池可用块均回到初始值。

A 的 small 输入 1,311,821 = 828,508 唯一 + 483,313 重复。large 输入 1,252,539 = 824,559 唯一 + 427,980 重复。根据 runner 实际接收的非填充半开区间，按原请求和模型维护连续前缀并集，校验没有空洞。重复部分按最近一次驱逐归因，跨恢复不重置并集。未观察到额外回滚或未归因重复，APC 关闭。另按历史公式逐题累加 prompt 长度 + 最后一次 8B 动作序号 − 1（无动作跳过），结果吻合。P 本身是另一条轨迹，唯一位置 830,690。

A 的 8B 动作共 188,400 次，占输出 24.41%，仍有 99.52% 的本轨迹 small 唯一位置需要 8B 计算。最后一次调用后平均仅剩 15.4 个输出。8B 需追上首次使用和上次调用后积累的历史，这部分初算计入唯一位置。即便消掉全部抢占，也要付出双模型前向和采样成本。""")
    line('## 2　长输出自然生成首轮\n\n所有组同时提交 256 题。块数、重算和占用均按 small/large 排列，纯 8B 没有 small。并发列为峰值驻留，增益分母为本轮 A.1 与 P.1。')
    line(table('组|可用块|并发|输出|秒|tok/s|对 A|对 P|抢占|重算|8B 动作|答对|准确率|J/千 token',map(perf,s)))
    line('### 交替复测\n\n按轮序列出。P+、P8 对 P，其余双模型对 A。中位增益按中位数之比计算。G 的同预算纯模型为 P+，F 的同精度纯模型为 P8。')
    line(table('组|三轮 tok/s|三轮答对数|吞吐范围|中位|逐轮增益|中位增益|纯模型|对纯模型|中位 J/千 token',map(repeats,q)))
    line(f"""R256 只保护恢复，较 A 首轮多 {data['R256.1']['tps']-a['tps']:.1f} tok/s，8B 重算减少 {1-data['R256.1']['R']['large']/a['R']['large']:.1%}。它和 E 的全部 token 与动作哈希一致，受害请求均 65 个，重复仅 3 次。准入日志显示保护只拦住恢复。D0 仅将原本会失败的物理分配前移到准入检查。D、E、R256 各仅一轮，无法确认约 2 tok/s 的 E 与 R256 速度差。

建议保留 R256 作为减少反复驱逐的可选开关，保留 C 作为限并发实验。G 增加显存仍有较多重复。若以这批任务的自然准确率和吞吐同时决策，继续用 BF16 纯 8B。若接受精度变化，先扩大样本并检查 FP8 scale，再决定是否用 P8 或 F。不将任何改动默认上线。""")
    line('### 固定轨迹，仅作诊断\n\n使用 A.1 的原 prompt，逐步在采样写回前覆盖 token 并按每题原长度停止。双模型同时覆盖动作，仍执行路由计算。纯模型全程 8B。两种回放的额外 Python 开销不同，分别相对 P-replay 和 A.replay 比较。回放评分继承 A，没有独立质量含义。')
    line(table('组|可用块|输出|抢占|请求|重复|短间隔|重算|秒|tok/s|组内增益',map(fixed,['P-replay.1','B-replay.1','A.replay','C.replay','G.replay','F.replay'])))
    line(f"""将同一纯 8B 的容量从 25,485 块降至 14,042 块，完全对齐 small 的 224,672 个位置，抢占从 0 变为 284。说明降低容量已足以重现接近 A 的压力。CPU 估算详见 cpu.txt，不用于测速。固定 token 和动作后，C、G、F 分别相对 A 变化 {gain(data['C.replay']['tps'],data['A.replay']['tps'])}、{gain(data['G.replay']['tps'],data['A.replay']['tps'])}、{gain(data['F.replay']['tps'],data['A.replay']['tps'])}。""")
    line('### 逐题差异\n\n首次位置从 1 开始，取 256 题中最早分歧。每题明细在 comparison.json 的 details 内。截断包括达到上下文或输出上限。评分比较只适用于这批固定样本。')
    line(table('组|参考|token 异题|动作异题|首次 token/动作|总输出变化|对→错|错→对',map(diff,s+[k+'.'+str(i) for i in [2,3] for k in q])))
    line("同一配置与该组首轮的比较如下。诊断轮不计入正式复测。")
    line(table('组|参考|token 异题|动作异题|首次 token/动作|总输出变化|对→错|错→对',[diff(k,True) for k in sorted(data) if ('within_group' in compare(k) or 'diagnostic_control' in compare(k))]))
    line(f"""F 的 8B 动作比例从 {pct(a['ratio'])} 变为 {pct(f['ratio'])}。P 和 P8 均为 100%。F 三轮动作占比分别为 {join(pct(r['ratio']) for r in rnd('F'))}。逐题哈希变化表明即便贪心采样，相同精度下改变批次组成也可能改变轨迹。F 第二轮对首轮的 256 题均有变化，最早 token 分歧为题 6709 的第 10 个 token，早于全局首个动作分歧（第 14 个）。F 三轮答对数 169、152、157，诊断轮 159。P8 的正式三轮均为 163。无法确定 FP8 双模型运行间差异的数值或实现根因，未做足以确定总体非劣的检验。""")
    line('## 3　容量、批次与时间分布')
    line(table('组|池|存储|B/块|总块|保留|可用|位置|每题均摊|实际 GiB',[x for k in ['A.1','P.1','B-replay.1','G.1','P+.1','F.1','P8.1'] for x in capacity(k)]))
    line("""每块 16 个 token，扣除 1 个保留块。A 实际按 24 / 32 GiB 配置，两个独立分配器没有共享页或固定块号绑定。learned 路由在 small 排定后先按公开历史预留 large 的物理页，决定走 8B 时才填充，导致两池页占用趋同。G 保持 3∶4，增加至 64 GiB。P 和 A 的显存峰值测得至少余 18,409 MiB，扣掉新增 8,192 MiB 后预计余 10,217 MiB。F、P8 保持 56 GiB，TRITON_ATTN 下启用 fp8，1 字节存储，未校准，K/V scale 默认 1。模型权重均 BF16。""")
    line(table('组|受害|重复|短间隔|最大次数|驻留均值|P50|P90|pending 峰值|8B 平均请求|8B 前向|平均位置|占用峰值|显存峰值 MiB|GPU %',map(details,s)))
    line(table('组|题数|长度 P10|中位|P90|最大|截断率|8B 动作|从未调用|末次中位|末次 P90|首次含恢复|单位置|多位置',map(dist,s)))
    line('驻留按调度步统计，含 pending。8B 批大小按实际非空前向统计，零起点计入首次或重新入场，其余按 1 和大于 1 个位置分类。每次的请求数和位置见 steps.csv.gz。')
    line(table('组|small 新入推迟|small 恢复推迟|large 推迟|等待段|累计请求步|最长步数|兜底次数',map(delay,['D0.1','D.1','E.1','R256.1'])))
    line('### 独立长输出 CUPTI 窗口\n\n基于已提交 token 到达 20 万至 25 万的完整步边界。表中 GPU 时间和无内核时间按窗口墙钟的百分比列出。')
    line(table('组|实际区间|秒|small|large|路由|采样|其他|标记|无内核|其中 >1ms|事件同步次数|同步墙钟 %',map(profile,['P','R256'])))
    line(profile_note())
    line('每千个有效输出，R256 在该窗口比 P 多用约 82 ms，其中约 55 ms 是额外的无计算内核时间。R256 的 467 次采样回读等待分成 small 311 次共 3.61 秒，large 156 次共 4.18 秒。P 的 236 次共 8.52 秒。回读次数增加，等待总秒数反而下降，仅凭次数无法认定同步是主要原因。')
    line("""GPU 采用 CUPTI 并发内核区间并集，按 runner.execute_model、sample_tokens 与 router.decide 外围标记分组。无计算内核间隙可能含拷贝、CPU 调度和同步等待。CPU 直接计时 small 与 large 采样回读 transfer_event.synchronize，未覆盖所有隐式同步，和 GPU 时间会重叠。首轮 .profile 的探针绑定 torch.cuda.Event，漏掉了实际使用的 torch.Event，其 0 次同步计数无效。表格仅使用更正后两次 .profile_sync 的结果。该段含采集开销，不能外推成全程比例。原始 kernels.bin 留在服务器，摘要见各 profile_sync 目录下 host.json 与 kernels.json。""")
    line((root/'code'/'methods.md').read_text())
    (root/'report.md').write_text('\n\n'.join(result)+'\n')
if __name__=='__main__':build()

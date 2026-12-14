"""Generate the report and audit tables from the portable package, without a GPU."""
from tables import *
import collections
rr,win,edges=generate()
D={r['run']:r for r in rr}
label={'early':'早期','middle':'中段','tail':'尾部'}
out=[]
def line(s):out.append(s.strip())
def table(header,records):
    line('|'+header+'|\n|'+'---|'*(1+header.count('|'))+'\n'+'\n'.join('|'+'|'.join(map(str,x))+'|' for x in records))
def pair(r,key):
    return '/'.join(str(r.get(m+'_'+key,'—')) for m in ('small','large'))
def val(t):return f'{t:.2f}'
def pct(t):return f'{t:.2%}'
def lst(xs):return ' / '.join(map(str,xs))
def account(k):return read(runs/k/'account.json')
def fw(x,k):return sum(v for name,v in x['stages'].items() if name.startswith(k+'_') or name=='head_'+k)
def mean_time(k):return median(D[k+'.'+str(i)]['ms_per_k'] for i in (1,2,3))
def read_comp(k):
    return [(r['token_sha'],r['route_sha']) for r in questions(runs/k)]
A=D['A.replay.1']
C=D['F-cap.replay.1']
R=D['R256.replay.1']
F=D['F.replay.1']
P=D['P8.replay.1']
f=[D['F.replay.'+str(i)] for i in (1,2,3)]
p=[D['P8.replay.'+str(i)] for i in (1,2,3)]
delta=[x['ms_per_k']-y['ms_per_k'] for x,y in zip(f,p)]
assert A['plan_hash']==C['plan_hash']
assert all(x['plan_hash']==F['plan_hash'] for x in f) and all(x['plan_hash']==P['plan_hash'] for x in p)
mixed=[D['F.mix.'+str(i)] for i in (1,2,3)]
same=len(set((v['token_sha'],v['route_sha']) for v in mixed))==1
orig=account('F.replay.profile')
pure=account('P8.replay.profile')
oracle=account('F.replay.profile.oracle')
ctrl=D['F.replay.control']
u=D['F.replay.oracle']
assert u['plan_hash']==ctrl['plan_hash']==F['plan_hash']==D['F.replay.profile.oracle']['plan_hash']
L1,L2,L3=F['small_logical'],F['large_logical'],P['large_logical']
logical=(28*L1+36*L2)/(36*L3)
line(f"""# Qwen3 双模型第二阶段实验

## 直接结论

1. 两次 FP8 冷启动在第 6 个调度步、首批 8B 前向就观察到不同的 top-2 logits，随后提交 token 不同，第 7 步才出现首次路由动作变化。固定批次后，首次 8B 前向写入的 36 层 KV 中，第 9 层开始出现字节差异。所有 scale 均为 1，未启用在线计算。确切产生差异的算子仍待确认。
2. 按首轮固定轨迹的变更顺序，同容量换 FP8 节省 {val(A['seconds']-C['seconds'])} 秒，再开放容量节省 {val(C['seconds']-F['seconds'])} 秒。后者占 {pct((C['seconds']-F['seconds'])/(A['seconds']-F['seconds']))}。只换 8B KV 回 BF16 并限制 small 可用页的自然生成三轮{'逐题输出与动作完全相同' if same else '仍有分歧'}，答对 {lst(v['correct'] for v in mixed)} 题。
3. 零抢占、同轨迹时，F-r 对 P8-r 的三轮配对差值中位为每千 token 多 {val(median(delta))} ms。三个采样窗口分别有约 71%、73%、93% 的额外时间处于无计算内核区间。small 前向也超过了节省的 8B 前向时间。以上均未用上一轮 BF16 局部占比推算。
4. 提前准备 8B → 0.6B 的元数据后，同期对照减实验组为 {val(ctrl['seconds']-u['seconds'])} 秒，折合 {val(ctrl['ms_per_k']-u['ms_per_k'])} ms/千 token。这里使用了未来信息，只有一组相邻对照。""")
line("""## 1　最早分歧现场

历史 F.1 与 F.2 全部 256 题输出不同。每题首次分歧序号（从 1 开始）最小 10、中位 82、P90 为 127.5。题 6709 第 10 个 token 是 3019 与 911，两边动作均为 large。历史文件保留提交顺序和逐题序列，没有保留每一步真实批内顺序与 logits。以下步骤取自本轮重新抓取。

保留同一批 256 个请求的完整预算，冷启动两次。预热 64 token 后执行 96 个真实调度步，按步停止并取消剩余请求。所有短测均零抢占。""")
table('事件|全局步|现场|观测',[
['首次数值差异','6','8B 第 1 行，题 4638，输出 5','相同 top-2 ID 773、1077，logits 33.25/32.75 与 33.00/32.50'],
['首次提交变化','6','8B 第 12 行，题 2921，输出 5','ID 1077/773 的 logits 从 31/31 变为 31/30.875，提交 773 与 1077'],
['首次路由翻转','7','题 2921，输出 6','前缀已不同，动作从 8B 变为 small'],
['首个同前缀翻转','62','题 10677，输出 33','score 0.190872 与 0.203194，阈值 0.2，补齐行数已变为 176 与 184']])
line("""首批 8B 有 22 行，实际与补齐均 5,016 个位置，图模式 NONE。全部为首次入场，旧 KV 长度为 0。题 2921 两边写入区间均为 [0,195)，游标为 195 / 0，最后物理 slot 为 133746。检查实际输入、位置、请求顺序、页表、物理 slot 与逻辑位置的对应。冷启动 22 行中有 9 行的 top-2 不同。两个短测共有 105 题在覆盖范围内输出不同，首次分歧的最小值、中位数、P90 为 5、39、51。其余尚未观察到分歧的题不参与这三个统计量。

同进程将请求、pending 和 KV 引用排空，确认两池完全可用后重复，96 步的有效结果一致，物理页号变化。排空不要求把显存逐字节清零。另两次冷启动强制使用 F.1 的前缀与动作，96 步批计划、逻辑位置及页表相同。保留真实路由和采样候选后再覆盖提交。""")
table('对照|small 本应翻转|8B top-2 异行|采样候选变化|首批 KV 内容',[
['FP8 同进程固定前缀','0/13,781','0/3,014','0','36 层均一致'],
['FP8 不同进程固定前缀','0/13,781','2,100/3,014','56','第 9 至 36 层不同，首批 13/22 行 top-2 变化'],
['仅 8B 改 BF16，独立进程','0/13,781','0/3,014','0','36 层均一致']])
line("""上表的固定前缀动作翻转率为 0%。历史自然生成在输出首次分歧前及分歧当步共有 22,103 个可比位置，其中 201 个动作不同。历史对照没有固定其他行和批计划，两种分母的意义不同。

**诊断边界。** 数值差异检测覆盖每行 raw top-2 和真实 sigmoid 分数，没有逐元素记录所有词表或层内激活。第 9 层指同形状复测时首次观察到写入的 KV 不同，差异可能来自此前的计算。未证明 FP8 转换、某一 attention 内核或某一层是根因。首个 8B 子批无旧历史，首个分歧早于动作翻转，证据不支持从 Router 随机性或旧页恢复开始排查。

**Scale 与归属。** 两侧实际为 TRITON_ATTN / TritonAttentionImpl，权重为 BF16，FP8 KV 在缓存中以 torch.uint8 保存。calculate_kv_scales=False，使用默认 Q/K/V scale。初始化、两个模型各自首个有效前向、预热后和正式开始前共 28 + 36 层均为 (1,1,1)。数值与层名 SHA-256 前缀为 small e053349f0a、large 85b32410b7。各进程内抽查的输入、位置、slot、block 表、KV 和 scale 地址两侧独立，跨阶段稳定。完整层名、指针与哈希见各短测 scales.json。""")
line('## 2　自然生成和固定回放分开统计\n\n自然生成使用相同的评分器与题序。A、P、F、P8 为上一轮同机数据。M 为本轮单独复测。')
table('配置|三轮 tok/s|正确数 /256|截断题数|8B 动作比例|抢占|逐题 token / 动作组合哈希种数',[
    [k,lst(val(v['tps']) for v in group),lst(v['correct'] for v in group),lst(v['truncated'] for v in group),lst(pct(v['ratio']) for v in group),lst(v['preempt'] for v in group),len(set((v['token_sha'],v['route_sha']) for v in group))] for k,group in [(m,[D[m+'.'+str(i)] for i in (1,2,3)]) for m in ('A','P','F','P8')]+[('M',mixed)]])
line("""M 使用 small FP8 与 large BF16。短测只换 large KV，small 仍有 28,085 块，large 为 14,562 块，未发生抢占。完整长跑中为避免 large 先耗尽，另外限制 small 到 14,042 块，采用与 A 相同的可用容量。故 M 的质量、速度与 F 的差异不能单独归因于精度。限制只作用于实验进程。三轮已保存全部逐题哈希与评分，复现性结论仅适用于这批请求和该配置。""")
table('固定回放|可用块 small/large|秒|tok/s|ms/千|抢占|重复位置 small/large|平均驻留|CPU 覆盖秒',[[v['run'],pair(v,'initial'),val(v['seconds']),val(v['tps']),val(v['ms_per_k']),v['preempt'],pair(v,'R'),val(v['resident_mean']),val((v.get('route_ns',0)+v.get('token_ns',0))/1e9)] for v in [A,C,F,P,f[1],p[1],f[2],p[2],R]])
line(f"""A-r 与 F-cap 的逐步批计划哈希相同（{A['plan_hash']}），small / large 的实际前向次数分别为 16,961 / 7,553。F-cap 保留 28,086 / 29,127 个物理块的张量与图，每池 1 个保留块，再由真实分配器占住 14,043 / 14,564 个块。A-r → F-cap → F-r 首轮共减少 {val(A['seconds']-F['seconds'])} 秒。若用 F-r 三轮墙钟中位数代入，容量份额为 {pct((C['seconds']-median(v['seconds'] for v in f))/(A['seconds']-median(v['seconds'] for v in f)))}。这一分解与变更顺序有关，放开容量的收益含并发、重算和尾部形状的变化。

F-r 与 P8-r 的吞吐中位分别为 {val(median(rates('F.replay')))} 和 {val(median(rates('P8.replay')))} tok/s。按轮配对的差为 {lst(val(x) for x in delta)} ms/千，配对中位 {val(median(delta))}。F-r 追平 P8-r 需提速的配对中位为 {pct(median(y['tps']/x['tps']-1 for x,y in zip(f,p)))}。R256-r 相对 A-r 固定轨迹提速 {pct(R['tps']/A['tps']-1)}，低于上一轮自然生成的 1.96%。两组各一轮，无法分离波动与轨迹因素。

回放逐步提交 771,875 个共同输出，双模型逐题动作也相同。纯模型忽略动作。CPU 覆盖秒只计读回后的 Python 覆盖循环，不含模型原有 readback，没有额外 GPU 同步。所有回放均保留真实模型、采样，双模型还保留 Router。回放的评分继承 A，不能用于判断新配置质量。""")
line('## 3　无抢占区段的绝对时间\n\n单位为 ms/千个有效输出。T 为窗口墙钟，K 为全 GPU 计算内核时间并集，G 为 T − K。Δ 取 F-r 减 P8-r。所有表格先按各自实际输出数归一化，显示值有舍入误差。')
table('窗口|F-r T / K / G|P8-r T / K / G|ΔT|ΔK|ΔG|ΔG/ΔT|small 前向|省下的 8B 前向',[
    [label[a['window']],lst(val(a[j]) for j in 'TKG'),lst(val(b[j]) for j in 'TKG'),*[val(a[j]-b[j]) for j in 'TKG'],pct((a['G']-b['G'])/(a['T']-b['T'])),val(fw(a,'small')),val(fw(b,'large')-fw(a,'large'))] for a,b in zip(orig,pure)])
line("""三个窗口的 small 前向都超过了节省的 8B 前向。但 F-r 的 K 均低于 P8-r 的 T，单靠该不等式不能排除通过减少空档追平的可能。中段 F-r 的 163.10 ms 与 P8-r 的 168.66 ms 仅差 5.56 ms，这要求几乎完全消掉 G。未将窗口比例外推到整轮。""")
table('组 / 窗口|实际输出区间|实际数|无 trace T 中位|扰动|平均驻留|平均 small / large 行数|仅拷贝|仅置值|无记录活动',[
 [k+' '+label[x['window']],str(x['first'])+'–'+str(x['last']),x['tokens'],val(y['unprofiled_ms1k']),pct(y['slowdown']),val(x['batches']['residency']['mean']),lst(val(x['batches'][m+'_rows']['mean']) if m+'_rows' in x['batches'] else '—' for m in ('small','large')),val(x['copy_only']),val(x['set_only']),val(x['idle'])] for k,seq in [('F',orig),('P8',pure)] for x in seq for y in win if y['run']==k+'.replay.profile' and y['window']==x['window']])
line('**设备分项**。前向含 LM head。MLP 以 SiLU 为锚点计入两侧门控/上投影和下投影、相关 split-K 汇合。其余项含其他投影、归一化、嵌入及前向准备。每步核对 28 或 36 次缓存写入与激活。')
table('组 / 窗口|模型|attention|KV 写入|MLP|投影归一化等|LM head|采样|路由|D2H 整组|等待 / 未被 K 覆盖',[
 [k+' '+label[x['window']],m,*[val(x['stages'].get(m+'_'+j,0)) for j in ('attention','cache_write','mlp','projection_norm_other')],val(x['stages']['head_'+m]),val(x['stages']['sample_'+m]),val(x['stages'].get('router',0)) if m=='small' else '—',format(x['movement'].get('d2h',0),'.4f') if m=='large' else '—',lst(val(v.get('wait_'+m,0)) for v in (x['waits'],x['gap_host']))] for k,seq in [('F',orig),('P8',pure)] for x in seq for m in ('small','large') if 'head_'+m in x['stages']])
line("""Router 动作和采样通过同一条回读路径传输，D2H 按组计一次。CPU 等待是实际 torch.Event 的 transfer_event.synchronize。只有未被 K 覆盖的部分落在 G 内，不能再次叠加。CUPTI 时间戳对齐 CPU、驱动提交、kernel、拷贝与置值，按区间交集计算。无记录活动仅表示未见上述设备事件。时间线、调用次数和有效行数见各 profile 目录以及 windows.csv。所有基线窗口只见一个计算流，无并发内核超额时间，事件标记开销计入 K，拷贝重叠另列。
    
首次入场、单位置、多位置以整批是否同质分类，混合批单列，不把批耗时按行均摊。每批真实行数、上下文与 query 长度、padding、图模式、执行时间在 batches.csv.gz。各类累计耗时在 account.json 的 kinds。""")
line('**CPU 时间与 GPU 空档的交集**。下表按 CPU 调用范围划分未被计算内核覆盖的时间，单位 ms/千 token。未标记部分、其他调用和全部明细见 windows.csv。它们是时间重合的观测，不能将每项都解释为可消除开销。')
table('组 / 窗口|调度|更新 runner 状态|准备输入|slot 与页表|前向提交区间|驱动提交|未标记',[
 [k+' '+label[x['window']],*[val(x['gap_host'].get(j,0)) for j in ('scheduler','_update_states','_prepare_inputs')],val(sum(x['gap_host'].get(j,0) for j in ('compute_slot_mapping','commit_slot_mapping','commit_block_table'))),*[val(x['gap_host'].get(j,0)) for j in ('_model_forward','launch','unmarked')]] for k,seq in [('F',orig),('P8',pure)] for x in seq])
line(f"""**旧 KV 逻辑读取估算**。零抢占 F-r 的 small 为 {L1:,}，large 为 {L2:,}，P8-r 为 {L3:,} 个旧位置。加权比值 (28 × L_small + 36 × L_large) / (36 × L_pure) = {logical:.6f}。同一行的多个 query 共享一次旧前缀。各模型初始 prompt 均为 56,889 个位置。新写入量含 prompt，依次为 828,508、824,559、828,508 个位置。由于分页、缓存、访存合并或多次读取，逻辑量与 DRAM 流量可能不同。""")
line('## 4　单项未来信息验证\n\n跨步边界取前一批最后一个真实 kernel 到下一批第一个真实 kernel 之间的无计算时间，扣掉标记。另按前后执行模型分类全部空档，包含步内。两种统计不可相加。下表只比较跨步，完整次数、分位数在 transitions.csv，逐条记录在 edges.csv.gz。')
table('窗口|small→small|small→large|large→small|P8 large→large|提前准备后 large→small|有 trace ΔT 回收',[
 [label[a['window']],*[val(a['cross_step'][k]['ms1k']) for k in ('small>small','small>large','large>small')],val(b['cross_step']['large>large']['ms1k']),val(c['cross_step']['large>small']['ms1k']),val(a['T']-c['T'])] for a,b,c in zip(orig,pure,oracle)])
o=read(runs/'F.replay.oracle'/'oracle.json')
line(f"""三个窗口跨步空档合计最长的都是 large→small。只对这一个方向提前准备元数据。用 F-r profile 中实录的 {o['count']:,} 个目标批次预生成位置、slot、长度、query 起点、discard 掩码和索引，在前一大模型前向发出后、采样前将元数据排入同一流。下步核对实际行序和游标，用本轮物理页表解析逻辑 slot，仍从当前批次取 token，使用真实模型和采样。离线准备 {val(o['prepare_seconds'])} 秒，排除在墙钟外。以要求未来信息的方式测试该段优化空间，不代表在线可用的加速。

最初尝试直接重用物理 slot 时，断言发现跨进程页号不一致，已中止并排除（slot_check.txt）。修正后 {o['remapped_steps']} 个批次、{o['remapped_slots']} 个位置的页映射与记录值不同，使用当前有效值。

无 trace 相邻对照 {val(ctrl['seconds'])} 秒、{val(ctrl['tps'])} tok/s，提前准备组 {val(u['seconds'])} 秒、{val(u['tps'])} tok/s，变化 {pct(u['tps']/ctrl['tps']-1)}。两边与 F-r 的逐步计划哈希、输出和动作完全相同。相对最初三轮 F-r 墙钟范围 {val(min(x['seconds'] for x in f))}–{val(max(x['seconds'] for x in f))} 秒，单次差异应谨慎解读。边界缩短也可能将部分准备工作移至上一批，应以全程及配对窗口的净变化为准。未改变等待策略、flush 阈值、可见上下文或生产默认值。""")
line('**判断**。目标切换的空档没有稳定缩短，三个窗口均略有增加。中段 F-r 与调度、runner 状态更新重合的空档合计约 38.67 ms/千 token，纯 8B 约 6.17 ms/千 token。两者差异大于输入元数据准备的差异。若继续定位，优先拆分调度与状态更新。当前数据不足以支持上线元数据预准备或启用双 FP8 作为稳定质量基线。')
line(Path('methods.md').read_text())
Path('report.md').write_text('\n\n'.join(out)+'\n')


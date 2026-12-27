"""May run during the job. Reads completed atomic files only."""
from pathlib import Path
from policy import *
from gaps import summarize
import html,datetime
def fmt(x,n=2):return '—' if x is None else f'{x:.{n}f}'
def pct(x):return '—' if x is None else f'{x*100:.2f}%'
def ci(d):
    r=np.random.default_rng(42)
    return np.percentile(r.choice(d,(10000,len(d))).mean(1)*100,[2.5,97.5])
def pair(g,p):
    files=sorted(Path('out',g,p).glob('*.json'))
    if not files:return None
    groups=[read(f) for f in files]
    rows=[r for x in groups for r in x['rows']]
    base={r['id']:r for f in Path('out/D',p).glob('*.json') for r in read(f)['rows']}
    if not all(r['id'] in base for r in rows):return None
    assert len(set(r['id'] for r in rows))==len(rows)
    assert all(r['prompt']==base[r['id']]['prompt'] for r in rows)
    a=np.array([int(x['ok']) for x in rows])
    b=np.array([int(base[x['id']]['ok']) for x in rows])
    d=a-b
    t=sum(x['elapsed'] for x in groups);n=len(rows)
    return dict(n=n,correct=int(a.sum()),acc=float(a.mean()),delta=float(d.mean()*100),ci=ci(d).tolist(),lost=int((d<0).sum()),gain=int((d>0).sum()),keep=float(a[b==1].mean()) if b.sum() else None,
      trunc=sum(x['finish']=='length' for x in rows),invalid=sum(not x['pred'] for x in rows),tokens=sum(len(x['ids']) for x in rows),big=sum(x['large'] for x in rows),switch=sum(sum(x['acts']) for x in rows) if g!='L' else None,sec=t,cps=float(a.sum()/t),preempt=sum(x['preempt'] for x in groups))
def chart(file,title,points):
    items=['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="540" viewBox="0 0 980 540"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="15" fill="#18334a">']
    def text(x,y,s,size=15):
        items.append(f'<text x="{x}" y="{y}" font-size="{size}">{html.escape(s)}</text>')
    def line(x,y,u,v):
        items.append(f'<path d="M{x} {y}L{u} {v}" stroke="#b6c6d2"/>')
    text(28,40,title,22);text(28,74,'相对 D 的准确率变化（百分点）')
    if not points:text(240,260,'暂无完成配对评测的物理实现')
    else:
        lo=min([0]+[p[0] for p in points]);hi=max([1]+[p[0] for p in points])*1.25
        span=max(2,max(abs(y) for x,y,s in points)*1.2)
        for i in range(5):
            y=100+85*i;line(90,y,935,y);text(26,y+5,fmt(span*(1-i/2),1))
            x=90+200*i;line(x,100,x,440);text(x-8,464,fmt(lo+(hi-lo)*i/4))
        for i,(x,y,s) in enumerate(points):
            u=90+800*(x-lo)/(hi-lo);v=270-y/span*170
            items.append(f'<circle cx="{u}" cy="{v}" r="6" fill="#007d73"/>')
            text(min(670,u+9),v-9-18*(i%2),s)
    text(28,515,'仅展示物理实现的留出成绩。离线 KL 和理想跳算均不作为实测收益。')
    items.append('</g></svg>');Path(file).write_text(''.join(items))
def make():
    cal=summarize(sorted(Path('out/D/cal').glob('*.json')))
    put('cal_gap.json',cal)
    from figures import gapchart
    gapchart(cal)
    a=ideal()
    rows=['# V100 单卡 KV 实验记录','',f"更新于 {datetime.datetime.now():%Y-%m-%d %H:%M:%S}（服务器时间），进度为 {Path('stage').read_text().strip()}。",'',
    '## 当前证据','',
    f"校准已完成 {cal['questions']}/64 题，接受 {cal['tokens']:,} 个 token。8B 处理 {cal['large_inputs']:,} 个输入位置，{cal['calls']:,} 次调用，合并为 {cal['flushes']:,} 批。共 {cal['g']:,} 个可替代位置。{cal['never']} 题未切换，最大等待 {cal['max_wait']} 轮。校准上限 1024 个输出，截断结果不计准确率。",'',
    '| g | 调用 | 调用占比 | 可替代位置 | 位置占比 |','|---|---:|---:|---:|---:|']
    for key,v in cal['bins'].items():rows.append(f"| {key} | {v['calls']} | {pct(v['call_frac'])} | {v['g']} | {pct(v['g_frac'])} |")
    rows+=['','![调用与位置占比](gap.svg)','','## A 增量映射','']
    if Path('probe/summary.json').exists():
        pr=read('probe/summary.json')
        rows+=[f"短回放仅核验路径，4 条轨迹各取前 64 个输出，{pr['flushes']} 个批次中有 {pr['paired']} 对可比，跳过 {pr['skipped']} 个位置。完整与理想后缀前向合计分别为 {pr['base_ms']:.2f}、{pr['ideal_ms']:.2f} ms。下一步 top-1 变化 {int(pr['top1_flips'])} 个，logits 最大绝对差 {pr['max_logit_delta']}。此短测未提速，不作为正式速度结果。",'']
    if a['pairs']:
        rows+=[f"理想回放 {a['pairs']} 对，真实 KV 已备好，最多跳过 {a['skipped']} 个位置，前向差额合计 {a['saved_s']:.3f} 秒。首个混合 prompt 的调用保留原样。比较顺序为短后缀、完整重算，存在顺序效应。分桶为同批可跳过的总数，不能据此给单个请求认定加速。",'','| 跳过数下界 | 批次 | 节省中位 ms | 总差 ms |','|---|---:|---:|---:|']
        for l,z in a['by_skipped'].items():rows.append(f"|{l}|{z['n']}|{fmt(z['median'],3)}|{fmt(z['sum'])}|")
    else:rows+=['等待同轨迹计时，当前不能判断哪些缺口值得映射。']
    if Path('probe/summary_first.json').exists():
        p0=read('probe/summary_first.json')
        rows+= [f"同一短轨迹的首轮基线 {p0['base_ms']:.2f} ms，跳算 {p0['ideal_ms']:.2f} ms。重跑不增加独立样本。",'']
    if Path('fit.json').exists():rows+=['',f"岭回归用 {read('fit.json')['n']} 个生成位置，逐层参数及哈希见 fit.json，权重见 ridge.pt。"]
    rows+=['','## B 窗口与完整头','']
    for file in sorted(Path('probe').glob('B_*.json')):
        v=read(file)
        rows+=[f"{file.stem} 环形缓存 GPU 短测覆盖 {len(v['positions'])} 次逐请求检查，最长位置 {max(v['positions'])}。第 0 层解码注意力对照最大绝对差 {v['maxerr']:.5f}。",'']
    for name in sorted(Path('.').glob('storage_B_*.json')):
        v=read(name);mb=2**20
        rows+=[f"并发 {v['b']}，k={v['k']}，W={v['W']}，{v['pages']} 个全历史页。小侧 KV 分配从 {v['old']/mb:.1f} 降至 {v['new']/mb:.1f} MiB，大侧 {v['large']/mb:.1f} MiB 不变。双侧分配节省 {pct((v['old']-v['new'])/(v['old']+v['large']))}，不能据此推断 8K 实际吞吐。",'']
    if Path('frozen.json').exists():
        rows.append('进入物理验证的配置为 '+', '.join(read('frozen.json')['groups'])+'。B 的两项数字为每层完整头数与窗口长度。A 的两项数字为百分比与阈值。')
    else:rows+=['候选尚未冻结。8K 下能保留的最少完整头数仍待验证。']
    if Path('metrics_dev.json').exists():
        rows+=['','| 条件 | 小模型 KL | top-1 | 漏切 | 误切 |','|---|---:|---:|---:|---:|']
        for key,v in read('metrics_dev.json')['B'].items():rows.append(f"|{key}|{fmt(v['kl'],5)}|{pct(v['top'])}|{pct(v['miss'])}|{pct(v['extra'])}|")
    if Path('heads.json').exists():
        hd=read('heads.json');qq=hd['samples']
        rows+=['',f"选头采样 {len(qq)} 个查询，其中位置至少 1024 的有 {sum(x['pos']>=1024 for x in qq)} 个，切换到大模型的有 {sum(x['action'] for x in qq)} 个，分数距阈值不超过 0.02 的有 {sum(abs(x['score']-.2)<=.02 for x in qq)} 个。类别有交叉。",'']
    rows+=['','## 长距离校准任务','', '仅验证原版 Duo 能完成检索，未用于留出结论。','']
    for name in ['cal3500','cal7500']:
        gt={x['id']:x['verifier']['answer'] for x in read('data/'+name+'.json')}
        xx=[r for file in Path('out/D',name).glob('*.json') for r in read(file)['rows']]
        if xx:rows.append(f"- {xx[0]['P']} 个输入 token，精确命中 {sum(x['finish']=='stop' and gt[x['id']]==x['pred'] for x in xx)}/{len(xx)}，截断 {sum(x['finish']=='length' for x in xx)}。")
    groups=sorted(p.name for p in Path('out').iterdir() if p.is_dir())
    allres={};pts=[];mem=[]
    for p in ['dev','dev3500','dev7500','test','test3500','test7500']:
        data={g:pair(g,p) for g in groups}
        if not data.get('D'):continue
        allres[p]=data
        rows+=['',f'## {p} 自由生成','', '|分组|答对/题数|准确率|差值 pp [95% CI]|对变错/错变对|截断/无效|总输出|秒|正确/秒|抢占|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for g,v in data.items():
            if not v:continue
            rows.append(f"|{g}|{v['correct']}/{v['n']}|{pct(v['acc'])}|{fmt(v['delta'])} [{fmt(v['ci'][0])}, {fmt(v['ci'][1])}]|{v['lost']}/{v['gain']}|{v['trunc']}/{v['invalid']}|{v['tokens']}|{fmt(v['sec'])}|{fmt(v['cps'],5)}|{v['preempt']}|")
    put('paired.json',allres)
    rows+=['','## 固定工作量','', '|配置|组别|秒中位 [Q1, Q3]|对 D 比值|','|---|---|---:|---:|']
    for f in sorted(Path('timing').glob('*/*.json')):
        if f.stem=='ref' or not (f.parent/'D.json').exists():continue
        q=read(f)['q'];speed=read(f.parent/'D.json')['q'][1]/q[1]
        rows.append(f"|{f.parent.name}|{f.stem}|{fmt(q[1])} [{fmt(q[0])}, {fmt(q[2])}]|{fmt(speed,3)}|")
        y=allres.get('test',{}).get(f.stem)
        if y and y['n']==128 and f.parent.name=='8192_2_7168' and f.stem!='L':
            label=f.stem+' B=2'
            pts.append((speed,y['delta'],label))
            s=Path('storage_'+f.stem+'_2.json')
            if s.exists():
                z=read(s);mem.append((100*(z['old']-z['new'])/(z['old']+z['large']),y['delta'],label))
            elif f.stem=='D':mem.append((0.,0.,label))
    chart('speed.svg','固定轨迹加速比 ×    /    7168 + 512，B=2',pts)
    chart('memory.svg','双侧常驻 KV 分配量节省 %    /    B=2，同页数',mem)
    rows+=['','## 解释范围','',
    '仅限 23667 的 V100 32GB。FP16、TP=1、eager、Triton attention、5 GiB KV、禁用前缀缓存。阈值 0.2，thinking 开，greedy，输出重复惩罚 1.15，seed 42。队列阈值 2B，最多等 1 轮。显存图按物理池分配量，不等于每个时刻的有效 KV 或 NVML。纯 8B 定长用独立原生生成。固定轨迹覆盖提交前记录分歧。调用计时只用于诊断。','',
    '题库为 TIGER-Lab/MMLU-Pro 的 test，排除原 256 题的 ID 与匹配题干，按学科分配，无法排除其他历史调参污染。合成查找要求最终段精确匹配，输入约 3447 和 7437 token。自然生成截断算未完成。配对区间按题重采样 10000 次。开发题与留出题分别报告，样本不足时不能证明非劣。96GB 机器未连接。','',
    '若表格为空，对应测量仍待完成或被筛选门槛排除，不能推断加速或准确率。']
    if Path('logs/warnings').exists():rows+=['','## 异常分支','',Path('logs/warnings').read_text()]
    Path('报告.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':make()

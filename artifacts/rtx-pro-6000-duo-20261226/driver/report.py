from common import *
from collections import defaultdict,Counter
from io import StringIO
from functools import lru_cache
tuning={'coarse','long','local','finalist','pure_coarse','pure_final'}
def csvfile(name,rows):
    buf=StringIO()
    keys=list(dict.fromkeys(k for row in rows for k in row)) or ['stage','group','rep']
    w=csv.DictWriter(buf,fieldnames=keys);w.writeheader();w.writerows(rows);write(name,buf.getvalue())
def fmt(n):return 'N/A' if n is None else f'{n:.3f}'
def pct(x):return 'N/A' if x is None else f'{x*100:.2f}%'
@lru_cache(maxsize=256)
def scores(path):
    with gzip.open(path,'rt') as f:return {x['id']:x['correct'] for x in map(json.loads,f)}
def build(jobs,bad,state):
    rows=[];index={};pairs=[];diag=[];unparsed=[]
    main=load('frozen.json') if Path('frozen.json').is_file() else {}
    p1=load('p1_frozen.json') if Path('p1_frozen.json').is_file() else {}
    for j in jobs:
        c=j['config'];path=j['path']
        for mode,v in j['result'].items():
            row=dict(stage=j['stage'],group=j['group'],rep=j['rep'],mode=mode,**{k:c[k] for k in ['B','G','F','W','kv','split','code']},config_hash=digest(c),path=path,**v)
            rows.append(row);index[row['stage'],row['group'],row['rep'],mode]=row
            if c.get('diag'):
                data=load(Path(path)/(mode+'.diag.json'))
                diag.append(dict(stage=row['stage'],group=row['group'],rep=row['rep'],mode=mode,**data['counters'],**data['metadata'],wait_p95_ms=data['wait_ms_p95'],tail=data['tail_s'],triggers=data['reasons'],overlap=data['overlap'],divergence=data['first_divergence']))
            if j['stage']=='main' and mode=='natural' and j['rep']=='1' and len(unparsed)<100:
                with gzip.open(Path(path)/'natural.jsonl.gz','rt') as f:
                    unparsed.extend([dict(id=x['id'],group=j['group'],tail=x['text'][-400:]) for x in map(json.loads,f) if not x['prediction']][:6])
    csvfile('runs.csv',rows);csvfile('tuning.csv',[r for r in rows if r['stage'] in tuning])
    csvfile('diagnostics.csv',diag);dump('unparsed.json',unparsed)
    def pair(stage,base,k,i,m):
        x=index.get((stage,base,i,m));y=index.get((stage,k,i,m))
        if not x or not y:return
        a=x['seconds'];b=y['seconds']
        res=dict(stage=stage,base=base,variant=k,rep=i,mode=m,baseline_s=a,variant_s=b,speedup=a/b-1,saved=1-b/a,tps_gain=y['tps']/x['tps']-1,p95_change=y['completion95']/x['completion95']-1,
            aligned=x['tokens_hash']==y['tokens_hash'],length_change=y['mean_len']/x['mean_len']-1)
        if x['accuracy'] is not None:
            left,right=(scores(r['path']+'/natural.jsonl.gz') for r in (x,y))
            assert left.keys()==right.keys()
            res.update(acc_delta=y['accuracy']-x['accuracy'],lost=sum(left[j] and not right[j] for j in left),gained=sum(right[j] and not left[j] for j in left))
        pairs.append(res)
    for stage,i,m in sorted({(r['stage'],r['rep'],r['mode']) for r in rows}):
        if stage=='aa':pair(stage,'A1','A2',i,m)
        elif stage=='main':
            for x,y in ['AB','AC','AD','BD','CD','PA','PB','PC','PD']:pair(stage,x,y,i,m)
            xs=[index.get((stage,k,i,m)) for k in 'ABCD']
            if all(xs):
                a,b,c,d=[r['seconds'] for r in xs]
                pairs.append(dict(stage=stage,rep=i,mode=m,base='ABCD',variant='interaction',interaction_s=d-b-c+a))
        elif stage=='tuned':pair(stage,'U','A',i,m)
        elif stage.startswith(('paired_','extra_','screen_')):
            k=stage[-1];pair(stage,'H' if k in 'EFG' else 'A',k,i,m)
        elif stage.startswith('cross'):
            pair(stage,'A','D',i,m);pair(stage,p1.get('H','D'),'E',i,m)
        elif stage.startswith('replay'):
            for g in 'BCDEG':pair(stage,'A' if g in 'BCD' else 'H',g,i,m)
    csvfile('paired.csv',pairs)
    noise=[abs(p['speedup']) for p in pairs if p['stage']=='aa' and p['mode']=='natural']
    bar=max(.02,2*med(noise)) if len(noise)>=2 else None
    summary=[];keep=[];reject=[];external={};pending=[]
    done=state.startswith('已结束')
    for base,g in [('U','A'),('A','B'),('A','C'),('A','D'),('B','D'),('C','D'),('H','E'),('H','F'),('H','G')]+[('P',g) for g in 'ABCD']:
        data=[p for p in pairs if p['base']==base and p['variant']==g and p['mode']=='natural' and (p['stage'] in ('main','tuned','paired_'+g,'extra_'+g))]
        if not data:continue
        speeds=[p['speedup'] for p in data];gain=med(speeds);wins=sum(x>0 for x in speeds)
        delta=med(p['acc_delta'] for p in data)
        tail=med(p['p95_change'] for p in data)
        primary=base=='A' or base=='H'
        eligible=bar is not None and len(data)>=4 and gain>bar and wins>=len(data)*.75 and delta>=-.02 and tail<=.10
        verdict='证据不足'
        if base=='P':external[g]=gain;verdict='部署参考'
        elif base=='U':verdict='调参对照'
        elif base in 'ABC' and not all(p['aligned'] for p in data):verdict='语义一致性未确认'
        elif not done:verdict='进行中'
        elif eligible:
            verdict='明确改善'
            if primary:keep.append(g)
        elif gain<0:
            verdict='负收益'
            if primary:reject.append(g)
        if tail>.10:verdict+='，P95 恶化超过 10%'
        if verdict=='证据不足' and primary:pending.append(g)
        summary.append(f"|{base} → {g}|{wins}/{len(data)}|{pct(gain)}|{pct(min(speeds))} 至 {pct(max(speeds))}|{pct(med(p['saved'] for p in data))}|{delta*100:+.2f}|{pct(tail)}|{verdict}|")
    lines=['# RTX PRO 6000 单卡实验','',state+' · '+time.strftime('%F %T %Z'), '']
    def setting(c):return ' '.join(k+str(c[k]) for k in ['B','G','F','W']) if c else '尚未冻结'
    if done:
        lines+=['建议保留 '+('、'.join(keep) or '暂无')+'。建议撤回 '+('、'.join(reject) or '暂无')+'。证据不足的组暂缓合入。推荐静态配置 '+setting(main.get('A'))+'。相同 KV 下相对纯 8B 的配对完成速度变化为 '+('，'.join(k+' '+pct(v) for k,v in external.items()) or '未取得有效对照')+'。','']
    else:lines+=['本页只列当前数据，实验结束前不作合入建议。','']
    lines+=['已校验 '+str(len(jobs))+' 个独立进程结果，失败 '+str(len(bad))+' 项。实际收益门槛 '+pct(bar)+'。','',
        '## 主表','', '以下为正式自然停止结果的中位数。时间单位为秒，吞吐按每秒计算。','',
        '|阶段|组|轮数|整批|题数/s|答对/s|tok/s|准确率|均长|截断率|TTFT P95|完成 P95|TPOT P95|抢占|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    table=defaultdict(list)
    for r in rows:
        if r['mode']=='natural' and r['split']=='formal' and r['accuracy'] is not None and r['stage']!='diagnostic':table[r['stage'],r['group']].append(r)
    for (stage,k),rs in sorted(table.items()):
        lines.append('|'+stage+'|'+k+'|'+str(len(rs))+'|'+'|'.join((pct if key in ['accuracy','truncated'] else fmt)(med(r[key] for r in rs)) for key in 'seconds qps correct_per_s tps accuracy mean_len truncated ttft95 completion95 tpot95 preemptions'.split())+'|')
    lines+=['','## 归因表','','|基准 → 变体|胜出|完成速度提升|范围|墙钟节省|准确率变化 pp|完成 P95 变化|判断|','|---|---:|---:|---|---:|---:|---:|---|',*summary]
    for mode in ('natural','512'):
        interaction=[p['interaction_s'] for p in pairs if p['mode']==mode and 'interaction_s' in p]
        if interaction:lines+=['',mode+' 交互项中位数 '+fmt(med(interaction))+' 秒，负值表示额外省时。']
    lines+=['','## 配置与诊断','',*(k+' 为 '+setting(main.get(k))+'。' for k in ['U','A','P']),
        'H 取 '+str(p1.get('H','待定'))+'。E 策略为 '+str(p1.get('policy','待定'))+'。F 只测只读预计算窗口和上限，未替代实际 CPU 输入准备。G 共用连续历史，保留每侧行复制。','',
        '筛查 '+json.dumps(p1.get('screen',{}),ensure_ascii=False),'','未执行或受限 '+json.dumps(p1.get('issues',{}),ensure_ascii=False),'',
        '正式诊断独立计时，不混入主表。等待与 CPU 区间见 diagnostics.csv，逐次 flush 见对应目录的 diag.json。GPU 显存取 PyTorch 峰值保留量。TTFT、TPOT 和完成时间来自 vLLM 请求统计。ITL 与精确 kernel 切换空档为 N/A，未启用逐 token 时间戳或 Nsight。回放保留真实前向与采样，在状态写入前覆盖结果，不计质量。','',
        '|诊断组|8B 占比|8B 前向|8B 位置|等待 P95 ms|小侧重入 ms|两侧 prompt H2D 字节|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for d in diag:
        if d['stage']=='diagnostic':
            q=index[d['stage'],d['group'],d['rep'],d['mode']]
            lines.append(f"|{d['group']}|{pct(q['big_ratio'])}|{q['flushes']}|{q['large_positions']}|{fmt(q['wait_p95_ms'])}|{fmt(d.get('S_add_request_again_ns',0)/1e6)}|{d.get('S_prompt_bytes',0)+d.get('L_prompt_bytes',0)}|")
    lines+=['','## 复现与限制','',
        '同一批次完成速度提升为基线时间除以变体时间减一，节省为一减去反向比值。先逐轮配对再取中位数。paired.csv 含各对原值、正确性翻转与定长吞吐变化。runs.csv 含所有组，tuning.csv 仅用于选参。额外补测单列阶段。样本量有限，无法证明质量等价。','',
        '从服务端 MMLU-Pro test 剩余题确定 256 题开发子集，按 ID 及规范化题干排除正式题。使用 Canary 最终回答段解析器并限制实际选项，未解析计错。纯 8B 与双模型共享输出惩罚实现。Pplus 为额外 1 GiB 的部署参考。原服务器 B512 依提交量限制到 256，旧版 grace 以 W1 近似。','',
        '执行 bash status.sh 查看状态，bash resume.sh 恢复，bash resume.sh --retry-failed 重试，bash stop.sh 停止，bash run_all.sh --report-only 重建报告。每个 attempt 目录有 command.sh，单独重跑请使用 bash replay_one.sh 加上该 attempt 目录路径。','',
        '## 失败记录','',*[str(b['task'])+' '+str(b['reason'])[-350:] for b in bad]]
    write('report.md','\n'.join(lines)+'\n')
def rebuild():
    jobs=[];bad=[]
    for d in sorted((R/'runs').glob('*/*/*')):
        for p in sorted(d.glob('attempt-*'),reverse=True):
            if done_ok(p):jobs.append(record(p));break
            if (p/'failure.json').exists():
                bad.append(dict(task=str(d),reason=load(p/'failure.json')['reason']));break
    progress=load('progress.json') if Path('progress.json').exists() else {}
    build(jobs,bad,'已结束' if progress.get('state')=='finished' else '阶段报告 '+progress.get('state','准备中'))

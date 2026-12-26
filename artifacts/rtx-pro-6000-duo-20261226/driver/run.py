from common import *
import argparse,traceback
from collections import Counter,defaultdict
import report
parser=argparse.ArgumentParser()
for flag in ('dry-run','resume','retry-failed','report-only'):parser.add_argument('--'+flag,action='store_true')
args=parser.parse_args()
dry=args.dry_run
jobs=[];bad=[];plan=[];times=[];stop=False;task=None;lockfd=None
budget=64
def cfg(b,g,f=0,w=0):return dict(B=b,G=g,F=f,W=w,kv=budget,pure=not f)
def label(c):return '-'.join(str(c[k]) for k in ('B','G','F','W'))
def unique(seq):return list({label(x):x for x in seq}.values())
def valid(r):return r is not None
def val(r,mode='natural'):return r['result'][str(mode)]
def eta():
    obs=[v['seconds'] for j in jobs for k,v in j['result'].items() if k=='natural' and v['requests']==256 and not j['config'].get('diag')]
    # Nominal branch, refreshed from actual rounds. No extrapolated quality.
    sample=Path("probeNat/result.json")
    seed=2*load(sample)['natural']['seconds'] if sample.exists() else 2.90*2*8192/64
    nat=med(obs) if obs else seed
    remain=max(0,estimate-len(jobs)-len(bad))
    completed_nat=sum('natural' in j['result'] for j in jobs)
    left_nat=min(remain,max(0,nominal.get('natural',97)-completed_nat))
    init=med([next(iter(j['result'].values()))['init'] for j in jobs]) if jobs else 43.61
    total=remain*(init+4)+left_nat*nat+max(0,nominal.get("fixed_equiv",110)-sum(int(k)*v['requests']/512/256 for j in jobs for k,v in j['result'].items() if k!='natural'))*2.90*2*512/64
    basis='256题自然轮中位数' if obs else ('128题自然短测墙钟按题数线性外推' if sample.exists() else '64 token 短测按上下文上限外推')
    return remain,round(total/3600,2),basis+'，独立进程建模和预热另计，后续筛选可能改变总轮数'
def beat(state='running',detail=None):
    if dry:return
    n,h,basis=eta()
    dump('progress.json',dict(state=state,run_id=R.name,pid=os.getpid(),gpu=GPU,heartbeat=time.strftime('%F %T %Z'),current=task,completed=len(jobs),
        pending_estimate=n if state!='finished' else 0,eta_hours_estimate=h if state!='finished' else 0,estimate_basis=basis,
        failed=len(bad),recent_failures=bad[-5:],detail=detail))
def terminate(p):
    if p.poll() is None:
        try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=20)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        except ProcessLookupError:pass
def validate(p,c):
    res=load(p/'result.json')
    eff=load(p/'effective.json')
    expected=load('splits/'+c['split']+'.ids')[:c['n']]
    for cap in c['modes']:
        k=str(cap or 'natural');v=res[k]
        assert v['requests']==len(expected)==c['n'] and v['seconds']>0 and v['tokens']>0
        if cap:assert v['tokens']==cap*len(expected)
        with gzip.open(p/(k+'.jsonl.gz'),'rt') as f:
            got=[json.loads(l) for l in f]
        assert [row['id'] for row in got]==expected and sum(len(row['tokens']) for row in got)==v['tokens']
        assert hashlib.sha256(json.dumps([row['tokens'] for row in got],separators=(',',':')).encode()).hexdigest()==v['tokens_hash']
        if c.get('diag'):assert (p/(k+'.diag.json')).is_file()
    assert eff['engine']['kv_cache_memory_bytes']==c['kv']<<30
    assert all(x['captures'] and x['captures'][-1]==c['G'] for x in eff['runners'])
def job(stage,group,rep,conf,modes=(0,),n=256,split='dev',code='base',required=False,**features):
    global task
    if stop:raise InterruptedError
    c=dict(conf,modes=list(modes),n=n,split=split,code=code,**features)
    assert c['B']<=n or stage in ['gate','smoke','check','trialcheck','pressure','replaycheck']
    c['manifest']=manifest_hash
    if c.get('replay') and not dry:c['reference_hash']=hashfile(c['replay'])
    if c.get('exp_policy') and not dry:c['policy_hash']=hashfile(c['exp_policy'])
    key=digest(c)
    d=R/'runs'/stage/group/str(rep)
    task=str(d.relative_to(R))
    assert task not in plan,task
    plan.append(task)
    if dry:
        result={str(m or 'natural'):dict(seconds=1+c['B']/1000,accuracy=.6,mean_len=900,completion95=1,preemptions=0,tokens_hash='abc',actions_hash='abc',cursor_hash='abc',big_ratio=.2,requests=n,tokens=n*(m or 900),tps=10) for m in modes}
        item=dict(stage=stage,group=group,rep=str(rep),config=c,path=task,result=result)
        jobs.append(item)
        return item
    d.mkdir(parents=True,exist_ok=True)
    def failed(reason):
        bad.append(dict(task=task,reason=reason))
        print('FAILED',task,reason,flush=True)
        beat()
        if required or 'device-side assert' in reason or 'illegal memory access' in reason or 'GPU has fallen' in reason or (len(bad)>=2 and all('timeout' in b['reason'] for b in bad[-2:])):raise RuntimeError(task+' '+reason)
        return None
    previous=sorted(d.glob('attempt-*'))
    for p in reversed(previous):
        if done_ok(p,key):
            item=record(p);jobs.append(item);return item
        if (p/'failure.json').exists() and not args.retry_failed and load(p/'failure.json')['key']==key:
            return failed(load(p/'failure.json')['reason'])
    for attempt in range(2):
        hw()
        p=d/f'attempt-{len(previous)+attempt+1:03}'
        p.mkdir();dump(p/'config.json',c)
        cmd=[sys.executable,'-u',str(R/'bench.py'),str(p)]
        env=os.environ.copy();env.update(CODE=code,PYTHONPATH=f"{R}/{code}:{R}/canary:{R}")
        write(p/'command.sh',f'cd {R}\nexport CODE={code}\nsource ./env.sh\n'+ ' '.join(cmd)+'\n')
        print(time.strftime('%F %T'),task,label(c),modes,flush=True)
        beat()
        started=time.monotonic()
        estimates=[v['seconds'] for j in jobs for v in j['result'].values() if v['requests']==n]
        limit=max(2400,8*max(estimates or [0]))*len(modes)
        issue=''
        with open(p/'log','w') as log:
            proc=subprocess.Popen(cmd,env=env,start_new_session=True,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lockfd.fileno(),))
            dump(p/'child.json',dict(pid=proc.pid,pgid=proc.pid,start=identity(proc.pid),timeout_s=limit))
            try:
                while proc.poll() is None:
                    if stop or time.monotonic()-started>limit:
                        issue='stop' if stop else 'timeout'
                        terminate(proc);break
                    try:proc.wait(timeout=12)
                    except subprocess.TimeoutExpired:beat(detail={'child':proc.pid,'elapsed_s':round(time.monotonic()-started)})
            finally:terminate(proc)
        write(p/'exitcode',str(proc.returncode))
        if stop:raise InterruptedError
        if not proc.returncode and not issue:
            try:validate(p,c)
            except Exception:issue=traceback.format_exc()[-800:]
        if issue or proc.returncode:
            tail=(p/'log').read_text(errors='replace')[-4000:]
            reason=issue or '\n'.join(x for x in tail.splitlines() if 'ProcessGroupNCCL' not in x)[-650:]
            dump(p/'failure.json',dict(key=key,reason=reason,exit=proc.returncode))
            if not attempt and any(t in tail for t in ['Resource temporarily unavailable','Connection reset','Address already in use','Stale file handle']):continue
            return failed(reason)
        files={q.name:hashfile(q) for q in p.iterdir() if q.is_file()}
        dump(p/'DONE',dict(key=key,files=files,elapsed=time.monotonic()-started))
        item=record(p);jobs.append(item)
        print('DONE',task,{k:round(v['seconds'],3) for k,v in item['result'].items()},flush=True)
        beat()
        if len(jobs)%5==0:publish('运行中')
        return item
def publish(state):
    if not dry:
        try:report.build(jobs,bad,state)
        except Exception:traceback.print_exc()
def select(sets,reference):
    rows={}
    for key,runs in sets.items():
        if not runs or any(r is None for r in runs):continue
        vals=[val(r) for r in runs]
        v={k:med(x[k] for x in vals) for k in ('accuracy','mean_len','completion95','preemptions','seconds')}
        v['spread']=(max(x['seconds'] for x in vals)-min(x['seconds'] for x in vals))/v['seconds']
        rows[key]=v
    if reference not in rows:raise RuntimeError('missing reference '+reference)
    ref=rows[reference]
    for k,v in rows.items():
        v['eligible']=v['accuracy']+.02>=ref['accuracy'] and v['completion95']<=ref['completion95']*1.1 and abs(v['mean_len']/ref['mean_len']-1)<=.05
    eligible=[k for k,v in rows.items() if v['eligible']]
    best=min(rows[k]['seconds'] for k in eligible)
    winner=min([k for k in eligible if rows[k]['seconds']<=best*1.02],key=lambda k:(rows[k]['spread'],rows[k]['preemptions'],rows[k]['completion95'],rows[k]['seconds']))
    if winner!=reference and rows[winner]['seconds']>=ref['seconds']*.98:winner=reference
    return winner,rows
def tune():
    global budget
    rec=cfg(128,1024,1024,2)
    u=cfg(256,512,1024,1)
    for i in [64,60,56]:
        budget=i;rec['kv']=i;u['kv']=i
        smoke=job('smoke','original',i,rec,[32],8,diag=True)
        if smoke:break
        if 'out of memory' not in bad[-1]['reason'].lower():raise RuntimeError('original smoke failed')
    else:raise RuntimeError('insufficient VRAM')
    job('smoke','B128',1,rec,[64],128,required=True)
    candidates=unique([cfg(b,512 if b<=64 else 1024,f*b,w) for b in [32,64,128,256] for f,w in [(2,1),(2,2),(8,2),(8,3)]]+[u])
    grid={label(x):x for x in candidates}
    def screen(stage,seq,cap):
        return sorted([r for x in seq if (r:=job(stage,label(x),1,x,[cap]))],key=lambda r:val(r,cap)['seconds'])
    short=screen('coarse',candidates,256)
    static={}
    for r in short:
        c=r['config'];static.setdefault(str(c['B']),grid[label(c)])
    if '32' not in static or '128' not in static:raise RuntimeError('missing static reference')
    longs=unique([*static.values(),rec,u])
    long={label(x):job('long',label(x),1,x,required=x==u) for x in longs}
    if all(val(r)['preemptions']>.1*256 for r in long.values() if r):
        x=cfg(96,512,768,2);grid[label(x)]=x;long[label(x)]=job('long',label(x),1,x)
    leaders={}
    for k in sorted([k for k in long if long[k]],key=lambda k:val(long[k])['seconds']):
        leaders.setdefault(grid[k]['B'],grid[k])
    static.update({str(b):x for b,x in leaders.items()})
    winners=list(leaders.values())[:2]
    local=[]
    for x in winners:
        gs=[256,512,1024,2048];j=gs.index(x['G'])
        tests=[dict(x,G=g) for g in gs[max(j-1,0):j+2] if g!=x['G'] and g>=x['B']]
        tests+=[dict(x,F=f) for f in [x['F']//2,x['F']*2]]
        tests+=[dict(x,W=w) for w in (x['W']-1,x['W']+1) if 1<=w<=4]
        local.extend([v for v in tests if label(v) not in long][:5])
    local=unique(local);grid.update({label(v):v for v in local})
    finalists=unique([winners[0],u]+[grid[label(r['config'])] for r in screen('local',local,512)]+winners)[:3]
    def finals(stage,seq):
        group={label(x):[] for x in seq}
        for rep in range(3):
            for x in seq[rep%len(seq):]+seq[:rep%len(seq)]:
                group[label(x)].append(job(stage,label(x),rep+1,x))
        return group
    duo=finals('finalist',finalists)
    win,summary=select(duo,label(u))
    a=grid[win]
    ps=[cfg(b,g) for b in (32,64,128,256) for g in (b,2*b,4*b)]
    gridp={label(x):x for x in ps}
    pr=screen('pure_coarse',ps,256)
    p0=cfg(256,512)
    contenders=[gridp[label(r['config'])] for r in pr[:2]]
    pure=finals('pure_final',unique(contenders+[p0]))
    pw,stats=select(pure,label(p0));p=gridp[pw]
    effective={}
    if not dry:
        for key,r in [('U',duo[label(u)][0]),('A',duo[win][0]),('P',pure[pw][0])]:effective[key]=load(Path(r['path'])/'effective.json')
    main=dict(A=a,U=u,P=p,static=static,selection=summary,pure_selection=stats,manifest=manifest_hash,effective=effective,
              rules='2pp quality, 10% p95, 5% length. Within 2% prefer low spread, preemptions, p95. Revert to reference for gain <2%.')
    if not dry:
        main.update({k:manifest[k] for k in ['sources','hardware','sampling','versions','data','weights','env','python']})
        main['inputs']={k:v for k,v in manifest['files'].items() if k.startswith('splits/')}
        freeze('frozen.json',main)
    return main
def same(a,b):
    if not a or not b:return False
    return all(all(v[k]==b['result'][m][k] for k in ['tokens_hash','cursor_hash','actions_hash']) for m,v in a['result'].items())
def compare_first(a,b):
    if dry or not a or not b:return None
    from diagnose import loadrows
    for m in a['result']:
        for x,y in zip(*[loadrows(Path(r['path'])/(m+'.jsonl.gz')) for r in (a,b)]):
            for i,(t,u) in enumerate(zip(x['tokens'],y['tokens'])):
                if t!=u or x['actions'][i]!=y['actions'][i]:return [m,x['id'],i,t,u,x['actions'][i],y['actions'][i]]
            if x['cursor']!=y['cursor']:return [m,x['id'],'cursor or length']
def flags(k):
    return dict(exp_small_packed_history=k in 'BD',exp_skip_prompt=k in 'CD')
def gates(main):
    a=main['A']
    def gate(g,i=1,**kw):
        return job('gate',g,i,a,[32,1024],16,code='base' if g=='original' else 'exp',diag=True,required=g=='original',**kw)
    x=gate('original');y=gate('original',2)
    on=['A'];issues={};trials={}
    for k in 'ABCD':
        r=gate(k,**flags(k))
        if not (same(x,r) or same(y,r)):
            issues[k]=compare_first(x,r) or '短测执行失败'
            if k=='A':return dict(on=on,issues=issues,H='A',variants={},eligible=[],original_drift=not same(x,y))
            continue
        if k!='A':on.append(k)
    pressure=dict(cfg(32,256,128,2),kv=3)
    for stage,config,modes,n,opts in [('check',a,[64],16,{'forced':True}),('pressure',pressure,[512],32,{})]:
        ref=job(stage,'original',1,config,modes,n,diag=True,**opts)
        for k in on.copy():
            if k=='A':continue
            r=job(stage,k,1,config,modes,n,code='exp',diag=True,**flags(k),**opts)
            if not same(ref,r) or (not dry and stage=='pressure' and val(r,512)['preemptions']==0):
                issues[k]=stage+' 未通过 '+str(compare_first(ref,r))
                on.remove(k)
    h='D'
    if h not in on:
        scored={}
        for k in on:
            r=job('parent',k,1,a,[512],code='exp',**flags(k))
            if r:scored[k]=val(r,512)['seconds']
        h=min(scored,key=scored.get) if scored else 'A'
    parent=flags(h)
    profile=job('profile',h,1,a,[512],code='exp',diag=True,profile=True,**parent)
    costs={}
    if profile and not dry:
        events=load(Path(profile['path'])/'512.diag.json')['events_ms_gpu_cpu']
        costs={k:med(x[0] for x in v) for k,v in events.items() if len(v)>=4 and min(x[0] for x in v)>0}
        if not all(any(k.startswith(side) for k in costs) for side in ('L','S')):costs={}
    if not dry:freeze('cost.json',costs)
    variants={'E':dict(parent,exp_policy=str(R/'cost.json')),'F':dict(parent,exp_overlap=True),'G':dict(parent,exp_shared=True)}
    eligible=[]
    for k,kw in variants.items():
        check=job('trialcheck',k,1,a,[32,1024],16,code='exp',diag=True,**kw)
        if not check or (k!='E' and not (same(x,check) or same(y,check))):
            issues[k]='原型短测失败 '+str(compare_first(x,check));continue
        if k=='G':
            r=job('pressure',k,1,pressure,[512],32,code='exp',diag=True,**kw)
            if not same(ref,r):issues[k]='共享槽抢占恢复失败';continue
        if k=='E' and profile:
            pair=[job('replaycheck',g,1,a,[512],code='exp',diag=True,replay=profile['path']+'/512.jsonl.gz',**params) for g,params in [('H',parent),('E',kw)]]
            if not all(pair):issues['E_replay']='定轨未完成，归因未解决'
        wins=0;complete=True
        for i,order in enumerate(['H'+k,k+'H'],1):
            pair={g:job('screen_'+k,g,i,a,[512],code='exp',**(parent if g=='H' else kw)) for g in order}
            if not all(pair.values()):complete=False;break
            wins+=int(val(pair[k],512)['seconds']<val(pair['H'],512)['seconds'])
        trials[k]=dict(wins=wins,complete=complete)
        if k=='F':issues[k]='只读预计算上限，未替换下一轮输入，不作为可合入优化'
        if complete and (k=='E' or k=='G' and wins>0):eligible.append(k)
        elif not complete:issues[k]='配对筛查执行失败'
    return dict(on=on,H=h,issues=issues,variants=variants,eligible=eligible,screen=trials,original_drift=not same(x,y),
                rule='D if valid else fastest valid fixed-512. E always after correctness, G if >=1 win, F upper bound only.',
                policy='CUDA event medians, missing buckets static' if costs else 'occupancy heuristic',cost_hash=digest(costs))
def formal(main,p1):
    a,u,p=main['A'],main['U'],main['P']
    h=p1['H'];on=p1['on']
    def run(stage,g,i,modes=(512,0),override=None,**opts):
        base=g in ('U','P','Pplus','A','A1','A2')
        conf=override or (u if g=='U' else p if g.startswith('P') else a)
        kw={} if base else p1['variants'][g] if g in ('E','F','G') else flags(h if g=='H' else g)
        return job(stage,g,i,conf,modes,split='formal',code='base' if base else 'exp',**kw,**opts)
    noise=[]
    for i in (1,2):
        r,t=[run('aa',k,i,required=True) for k in ['A1','A2']]
        noise.append(abs(val(r)['seconds']/val(t)['seconds']-1))
    threshold=max(.02,2*med(noise))
    core=[]
    for i,order in enumerate(['ABDC','BCAD','CDBA','DACB'],1):
        line={}
        for g in (('P'+order) if i%2 else (order+'P')):
            if g=='P' or g in on:line[g]=run('main',g,i,required=g=='A')
        core.append(line)
    if a!=u:
        for i,order in enumerate(['UA','AU','UA'],1):
            for k in order:run('tuned',k,i,[0])
    # One extra GiB reuses the freed 0.6B BF16 weights, conservatively rounded down.
    for i in (1,2):run('deploy','Pplus',i,[0],dict(p,kv=p['kv']+1))
    publish('P0 已完成，正在运行 P1')
    for k in p1['eligible']:
        for i,order in enumerate(['H'+k,k+'H',k+'H','H'+k],1):
            for g in order:run('paired_'+k,g,i)
    for b in [32,128]:
        if a['B']==b:continue
        names=list(dict.fromkeys(['A']+(['D'] if 'D' in on else [])+([h,'E'] if 'E' in p1['eligible'] else [])))
        for i,order in enumerate([names,names[::-1]],1):
            for g in order:run('cross'+str(b),g,i,[0],main['static'][str(b)])
    diagnostics={}
    for g in on+p1['eligible']:
        diagnostics[g]=run('diagnostic',g,1,[0],diag=True)
    base=diagnostics['A']
    aa=[r for r in jobs if r['stage']=='aa']
    drift=len({val(r)['tokens_hash'] for r in aa})>1
    targets=set()
    reasons={}
    for g in on[1:]+p1['eligible']:
        parent='A' if g in on else 'H'
        if parent=='A':pairs=core
        else:pairs=[{j['group']:j for j in jobs if j['stage']=='paired_'+g and j['rep']==str(i)} for i in range(1,5)]
        pairs=[r for r in pairs if r.get(g) and r.get(parent)]
        if not pairs:continue
        def speed(m):return med(val(r[parent],m)['seconds']/val(r[g],m)['seconds']-1 for r in pairs)
        why=[]
        if abs(speed('natural'))<=threshold:why.append('noise')
        if speed('natural')*speed(512)<0:why.append('opposite')
        if any(abs(val(r[g])['tokens']/val(r[parent])['tokens']-1)>.02 for r in pairs):why.append('length')
        if drift or any(val(r[g])['tokens_hash']!=val(r[parent])['tokens_hash'] for r in pairs):why.append('tokens')
        if diagnostics.get(g) and base and val(diagnostics[g])['actions_hash']!=val(base)['actions_hash']:why.append('actions')
        if why or g=='E':
            targets.update((parent,g))
            reasons[g]=why
        if why:
            for i,order in enumerate([g+parent,parent+g],1):
                for k in order:run('extra_'+g,k,i)
    if base:
        for g in sorted(targets):run('replay',g,1,[0],diag=True,replay=base['path']+'/natural.jsonl.gz')
    if not dry:dump('followup.json',dict(noise=noise,threshold=threshold,drift=drift,reasons=reasons))
def pipeline():
    main=tune()
    publish('基线已冻结')
    p1=gates(main)
    if not dry:
        freeze('p1_frozen.json',p1)
        assert verify('frozen.json')==main and verify('p1_frozen.json')==p1
        assert info()['code_hash']==manifest_hash
        if p1.get('cost_hash'):assert digest(verify('cost.json'))==p1['cost_hash']
    formal(main,p1)
def shutdown(*a):
    global stop
    stop=True
if __name__=='__main__':
    if args.report_only:
        report.rebuild();sys.exit()
    manifest=info()
    manifest_hash=manifest['code_hash']
    nominal=load('dry-run.json') if Path('dry-run.json').exists() else {}
    estimate=nominal.get('count',171)
    if dry:
        pipeline()
        dump('dry-run.json',dict(count=len(plan),natural=sum("natural" in j["result"] for j in jobs),fixed_equiv=sum(int(k)*v["requests"]/512/256 for j in jobs for k,v in j["result"].items() if k!="natural"),stages=Counter(j['stage'] for j in jobs),tasks=plan))
        print('dry-run',len(plan),Counter(j['stage'] for j in jobs));sys.exit()
    runlock=open('driver.lock','w')
    fcntl.flock(runlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,shutdown);signal.signal(signal.SIGINT,shutdown)
    dump('driver.json',dict(pid=os.getpid(),pgid=os.getpgrp(),start_ticks=identity(os.getpid()),root=str(R),gpu=GPU,start=time.strftime('%F %T'),run_id=R.name))
    print('START',load('driver.json'),flush=True)
    try:
        try:lockfd=lock()
        except BlockingIOError:
            saved=load('preflight-pid.json')
            pid=saved['pid']
            assert identity(pid)==saved['start_ticks'] and Path(f'/proc/{pid}/cwd').resolve()==R
            assert b'bench.py\0probeNat' in Path(f'/proc/{pid}/cmdline').read_bytes()
            task='等待本实验的自然停止预检释放 GPU'
            while not stop:
                beat('queued',{'preflight_pid':pid})
                try:lockfd=lock();break
                except BlockingIOError:
                    if not Path(f'/proc/{pid}').exists() or identity(pid)!=saved['start_ticks']:
                        time.sleep(1);lockfd=lock();break
                    time.sleep(5)
            if stop:raise InterruptedError
        task='环境和权重校验';beat()
        print('GPU',hw(),flush=True)
        with open('weight_check.log','a') as log:
            process=subprocess.Popen(['sha256sum','-c','weights.sha256'],stdout=log,start_new_session=True)
            try:
                while process.poll() is None:
                    if stop:raise InterruptedError
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:beat()
                if process.returncode:raise RuntimeError('weight hash mismatch, see weight_check.log')
            finally:terminate(process)
        if stop:raise InterruptedError
        print('READY',manifest_hash,flush=True)
        pipeline()
        task=None;beat('finished');publish('已结束' if not bad else '已结束，有失败项')
    except InterruptedError:
        beat('stopped');publish('手动中断');sys.exit(130)
    except Exception as e:
        traceback.print_exc();beat('failed',str(e));publish('中断 '+str(e));sys.exit(1)

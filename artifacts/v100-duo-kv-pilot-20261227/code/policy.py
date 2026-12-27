from pathlib import Path
from collections import defaultdict
import json,sys,math
import numpy as np
def read(p):return json.loads(Path(p).read_text())
def put(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=1))
def div(x,y):return x/y if y else None
def stats(part):
    B=defaultdict(list);A=defaultdict(list)
    for p in sorted(Path('fixed/B',part).glob('*.json')):
        x=read(p)
        for tag,values in x['tests'].items():
            for i,z,d in zip(x['indices'],values,x['actions']):
                B[tag].append(z+[d,x['P']+i])
    for p in sorted(Path('fixed/A',part).glob('*.json')):
        x=read(p)
        if not x.get('cuts'):continue
        for tag,obj in x['tests'].items():
            for j,((c,g,t),v) in enumerate(zip(x['cuts'],obj['metrics'])):
                if tag.startswith('single') and j!=max(range(len(x['cuts'])),key=lambda l:x['cuts'][l][1]):continue
                A[tag].append(v+[g,t,j])
    def bs(vals):
        kl,top,p,q,act,length=np.array(vals).T
        d=p>=.2;e=q>=.2
        return dict(n=len(kl),kl=kl.mean(),top=top.mean(),shift=np.abs(q-p).mean(),recall=div(np.sum(d&e),np.sum(d)),miss=div(np.sum(d&~e),np.sum(d)),extra=div(np.sum(~d&e),np.sum(~d)),vs_recorded=np.mean(d==act))
    def astats(vals):
        kl,top,g,t,j=np.array(vals).T
        u=dict(n=len(kl),kl=kl.mean(),top=top.mean())
        for name,a,edges in [('g',g,[0,1,4,8,16,32,64]),('switch',j,[0,1,10,100,500]),('pos',t,[0,512,1024,2048,4096])]:
            u[name]={}
            for l,r in zip(edges,edges[1:]+[1e9]):
                m=(a>=l)&(a<r)
                if m.any():u[name][l]=[int(m.sum()),float(kl[m].mean()),float(top[m].mean())]
        return u
    d=dict(B={k:bs(v) for k,v in B.items()},A={k:astats(v) for k,v in A.items()})
    put('metrics_'+part+'.json',d)
    return d
def ideal():
    rows=[r for p in Path('oracle').glob('*.json') for r in read(p)['flushes']]
    sec=sum(read(p)['elapsed'] for p in Path('out/D/cal').glob('*.json'))
    base=sum(r.get('base_ms',0) for r in rows)
    ideal=sum(r.get('ideal_ms',0) for r in rows)
    values=[r['base_ms']-r['ideal_ms'] for r in rows if 'base_ms' in r]
    delta=(base-ideal)/1000
    result=dict(batches=len(rows),pairs=len(values),base_ms=base,ideal_ms=ideal,saved_s=delta,diagnostic_fraction=delta/sec if sec else None,skipped=sum(r['skipped'] for r in rows),g=sum(sum(r['g']) for r in rows),by_skipped={})
    for a,b in [(1,4),(4,8),(8,16),(16,32),(32,64),(64,100000)]:
        v=[r['base_ms']-r['ideal_ms'] for r in rows if a<=r['skipped']<b]
        if v:result['by_skipped'][a]=dict(n=len(v),median=float(np.median(v)),sum=sum(v))
    put('oracle_summary.json',result)
    return result
def freeze():
    metrics=[stats(p) for p in ['dev','dev3500','dev7500']]
    candidates=[]
    for k in (2,4):
        for w in [256,512,1024]:
            tag=f'B{k}_{w}_0'
            r=[m['B'][tag] for m in metrics]
            risk=max(z['kl']+z['shift']+(1-z['top']) for z in r)
            saving=1-(144*8192+14*(k*8192+(8-k)*w))/(256*8192)
            candidates.append(dict(group=f'B_{k}_{w}',risk=risk,saving=saving))
    # Pick the lowest worst-case local perturbation with about 20% capacity gain.
    best=min((x for x in candidates if x['saving']>=.19),key=lambda x:x['risk'])
    a=ideal()
    groups=[best['group']]
    if a['pairs'] and a['diagnostic_fraction']>=.05:
        usable=[(v['kl'],k) for k,v in metrics[0]['A'].items() if k in ('cont_100_1','cont_50_1') and v['top']>=.95]
        if usable:groups.append('A_'+min(usable)[1].split('_',1)[1])
    put('frozen.json',dict(groups=groups,candidates=candidates,ideal=a))
    print(*groups)
def gate():
    chosen=[]
    def acc(group,part):
        rows=[r for p in Path('out',group,part).glob('*.json') for r in read(p)['rows']]
        assert len(rows)==(64 if part=='dev' else 32)
        return sum(r['ok'] for r in rows)/len(rows)
    for g in read('frozen.json')['groups']:
        if len(list(Path("out",g,"dev7500").glob("*.json")))!=16:continue
        if all(acc(g,part)>=acc('D',part)-tol for part,tol in [('dev',.02),('dev3500',.05),('dev7500',.05)]):chosen.append(g)
    put('holdout.json',dict(groups=chosen));print(*chosen)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='gate':gate()
    else:print(json.dumps(stats('dev'),indent=1)[:2500])

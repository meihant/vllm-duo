"""Build runs.csv and report.md from the compact export. No GPU or model files needed."""
import csv, gzip, hashlib, json, statistics, math
from pathlib import Path
from collections import Counter
from statistics import median

root=Path(__file__).resolve().parents[1]
runs=root/'runs'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
def mode(k):
    return next((t for t in ('stress','profile','diag','replay') if t in k),'natural')
def flatten(d,pre=''):
    for key,val in d.items():
        name=pre+key
        if isinstance(val,dict):yield from flatten(val,name+'_')
        elif isinstance(val,list):yield name,json.dumps(val)
        else:yield name,val
def export_csv(allrows):
    with (root/'runs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in allrows for k in row)))
        writer.writeheader()
        writer.writerows(allrows)
def gain(x,y):return '{:+.2f}%'.format(100*(x/y-1))
def pct(x):return '{:.2%}'.format(x)
def t(x):return '{:.1f}'.format(x)
def pair(d):
    return '/'.join(str(d.get(k,0)) if k=='large' or 'small' in d else '—' for k in ('small','large'))
def validate(d,r,q):
    assert r['questions']==len(q)==len(set(x['id'] for x in q))
    assert sum(x['output_len'] for x in q)==r['output']
    assert math.isclose(sum(x['correct'] for x in q)/len(q),r['accuracy'])
    assert r['initial']==r['final']['free'] and not any(r['final']['pending'])
    assert not any(r['final']['runner_refs'].values()) and not r['final']['worker'] and not r['final']['scheduler']
    ev=rows(d/'evictions.jsonl')
    assert r['N']==r['resumed']==len(ev)
    assert r['V']==len(set(e['rid'] for e in ev))
    assert r['again']==r['N']-r['V'] and r['short']==sum(e['short'] for e in ev)
    assert not r['unattributed']
    assert r['U']['large']==sum(x['prompt_len']+x['last_large']-1 for x in q if x['last_large'])
    for k in r['initial']:
        assert r['T'][k]-r['U'][k]==r['R'].get(k,0)==sum(e[k] for e in ev)
    assert math.isclose(r['tps'],r['output']/r['seconds'])
    with gzip.open(d/'power.csv.gz','rt') as f:
        next(f)
        power=[(float(a[0]),float(a[3])) for a in csv.reader(f)]
    start,end=read(d/'window.json')
    joules=0
    for (a,u),(b,v) in zip(power,power[1:]):
        lo,hi=max(a,start),min(b,end)
        if hi>lo:joules+=(u+(v-u)*((hi+lo)/2-a)/(b-a))*(hi-lo)
    assert math.isclose(joules,r['joules'],rel_tol=1e-7)
    assert math.isclose(joules*1000/r['output'],r['J1k'],rel_tol=1e-7)
    with gzip.open(d/'steps.csv.gz','rt') as stream:
        step=Counter()
        for x in csv.DictReader(stream):
            if x['runner']:step[x['runner']]+=int(x['logical_positions'])
        assert step==r['T']
    if (d/'audit.json').exists():
        a=read(d/'audit.json')
        assert not a['late'] and not a['detached'] and not a['still_preempted']
        assert not any(a['remaining_block_refs'].values())
        assert len(rows(d/'finished.jsonl'))==len(q)
        fs=rows(d/'failures.jsonl')
        for e in ev:
            f=fs[e['failure']]
            assert f['phase']=='decode' and f['pool']==e['pool'] and f['need']>f['free'][f['pool']]
            assert e['freed']==e['held'] and e['restored']>e['step']
        assert len(fs)==sum(r['failed'].values())
        if a['first']:
            assert [x['step'] for x in rows(d/'first_window.jsonl')]==list(range(max(1,a['first']-32),a['first']+33))
        path=d/'intervals.csv.gz'
        if path.exists():assert hashlib.sha256(path.read_bytes()).hexdigest()==read(d/'union_check.json')['interval_sha']
def collect():
    result={}
    allrows=[]
    for p in sorted(runs.glob('*/result.json')):
        d=p.parent
        k=d.name
        r=read(p)
        q=rows(d/'questions.jsonl')
        c=read(d/'config.json')
        b=read(d/'comparison.json')
        validate(d,r,q)
        if b:
            ref=rows(runs/b['reference']/'questions.jsonl')
            assert [x['id'] for x in q]==[x['id'] for x in ref]
            for attr in ('token','route'):
                count=sum(a[attr+'_sha']!=x[attr+'_sha'] for a,x in zip(ref,q))
                assert count==b[attr+'_diff']
                if mode(k)=='replay' and (attr=='token' or 'small' in r['T']):assert count==0
        r.update(correct=sum(x['correct'] for x in q),actions=sum(x['large'] for x in q),
                 truncated=r['finish'].get('length',0)/r['questions'])
        delays=rows(d/'delays.jsonl')
        assert sum(x['blocks'] for x in delays)==sum(r['blocked'].values())
        r.update(delay_episodes=len(delays),sum_delay_steps=sum(x['wait_steps'] for x in delays),
                 max_delay_steps=max((x['wait_steps'] for x in delays),default=0))
        for model in r['T']:r['R'].setdefault(model,0)
        for key in ['submitted','resident_cap','effective_cap','guard_tokens','restore_only','flush_positions']:
            r[key]=c[key]
        result[k]=r
        row={'label':k,'mode':mode(k),'kv_dtype':c['engine'].get('kv_cache_dtype','bf16')}
        row.update(flatten(r))
        row.update({'diff_'+key:x for key,x in b.items() if key not in ('details','diagnostic_control','within_group')})
        allrows.append(row)
    export_csv(allrows)
    print('Validated',len(allrows),'runs')
    return result
if __name__=='__main__':collect()

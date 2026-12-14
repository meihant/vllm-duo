"""Generate compact per-run and per-window CSVs. Pure standard library, run at package root."""
from pathlib import Path
import csv, gzip, json, statistics, math, hashlib
from statistics import median
runs=Path('runs')
def read(p):return json.loads(p.read_text())
def questions(d):return [json.loads(l) for l in (d/'questions.jsonl').read_text().splitlines()]
def result(k):return read(runs/k/'result.json')
def series(k):return [result(k+'.'+str(j)) for j in (1,2,3)]
def rates(k):return [r['tps'] for r in series(k)]
def save(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        w.writeheader()
        w.writerows(rows)
def kind(k):
    if '.short' in k:return 'short'
    if '.profile' in k:return 'profile'
    if 'replay' in k:return 'replay'
    return 'natural'
def roundrow(d):
    r=read(d/'result.json')
    k=d.name
    row=dict(run=k,phase='previous' if d.parent.name=='prior' else 'current',kind=kind(k),preempt=r['N'])
    if row['kind']=='short':
        return dict(**row,steps=r['steps'],repeats=r['repeat'])
    q=questions(d)
    assert len(q)==r['questions']==256 and sum(x['output_len'] for x in q)==r['output']
    assert sum(x['correct'] for x in q)==r['accuracy']*len(q)
    assert r['initial']==r['final']['free'] and not any(r['final']['pending'])
    for m in r['T']:
        assert r['T'][m]==r['U'][m]+r['R'].get(m,0)
        row.update({m+'_'+key:r[key].get(m,0) for key in ['initial','T','U','R','logical','forwards','pool_peak'] if key in r})
    if row['kind']!='natural':
        for a,b in zip(q,questions(Path('prior/A.1'))):
            assert a['id']==b['id'] and a['token_sha']==b['token_sha'] and a['correct']==b['correct']
            if 'small' in r['T']:assert a['route_sha']==b['route_sha']
    def sha(key):
        return hashlib.sha256(b''.join(bytes.fromhex(x[key]) for x in q)).hexdigest()
    row.update({x:r[x] for x in ['seconds','output','tps','accuracy','ratio','gpu','J1k','joules','V','again','short','plan_hash'] if x in r})
    row.update(correct=int(r['accuracy']*256),truncated=r['finish'].get('length',0),truncation=r['finish'].get('length',0)/256,
        ms_per_k=1e6/r['tps'],resident_mean=r['active']['mean'],resident_max=r['active']['peak'],
        token_sha=sha('token_sha'),route_sha=sha('route_sha'),**r.get('replay_overhead',{}))
    return row
def generate():
    rr=[roundrow(p.parent) for base in [Path('prior'),runs] for p in sorted(base.glob('*/result.json'))]
    save('runs.csv',rr)
    win=[]
    edges=[]
    plain=[]
    for p in sorted(runs.glob('*/windows.json')):
        for x in read(p):
            plain.append(dict(run=p.parent.name,**x))
    save('windows_raw.csv',plain)
    for p in sorted(runs.glob('*/account.json')):
        k=p.parent.name
        family=k.split('.')[0]+'.replay.'
        for i,item in enumerate(read(p)):
            assert abs(item['T']-item['K']-item['G'])<1e-6
            assert abs(item['G']-item['idle']-item['copy_only']-item['set_only'])<1e-6
            assert abs(item['K']-sum(item['stages'].values()))<1e-5
            base=median(v['ms_per_k'] for v in plain if v['run'] in [family+str(a) for a in (1,2,3)] and v['name']==item['window'])
            row=dict(run=k,unprofiled_ms1k=base,slowdown=item['T']/base-1)
            row.update({a:b for a,b in item.items() if not isinstance(b,(list,dict))})
            for sub in ['stages','calls','waits','movement','bytes','gap_host']:
                row.update({sub+'_'+x:y for x,y in item[sub].items()})
            for sub,v in item['batches'].items():
                row.update({sub+'_'+x:y for x,y in v.items()})
            win.append(row)
            for t in ['gap_types','cross_step']:
                for transition,v in item[t].items():
                    edges.append(dict(run=k,window=item['window'],scope=t,transition=transition,**v))
    save('windows.csv',win)
    save('transitions.csv',edges)
    print('verified',len(rr),'runs and',len(win),'CUPTI windows')
    return rr,win,edges
if __name__=='__main__':generate()

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import numpy as np

shapes=json.loads(Path('shapes.json').read_text())
segments=json.loads(Path('segments.json').read_text())
choices=json.loads(Path('choices.json').read_text())
source={(s['m'],s['graph']):s for s in shapes}
names={int(i):n for i,n in (v.split('\t',1) for v in Path('names.tsv').read_text().splitlines())}
dt=np.dtype([(n,'<u8') for n in ('start','end','node')]+[(n,'<u4') for n in ('name','stream','graph','x','y','z','device','ctx')])
k=np.fromfile('kernels.bin',dt)
k.sort(order='start')
ids={n:i for i,n in names.items()}
starts=np.flatnonzero(k['name']==ids['replay_begin'])
ends=np.flatnonzero(k['name']==ids['replay_end'])
# Trace enabled after warmup markers.
assert len(starts)==len(ends)==len(segments)
samples=defaultdict(list)
mismatches=set()
for seg,start,end in zip(segments,starts,ends):
    key=(seg['m'],seg['graph'])
    p=seg['proj']
    rr=k[start+1:end]
    assert len(rr)>=36 and (rr['graph']!=0).all()==seg['graph']
    assert bool((rr['graph']==0).all()) == (not seg['graph'])
    assert len(set(rr['stream']))==1
    if seg['impl']=='A':
        actual={(names[r['name']],int(r['x']),int(r['y']),int(r['z'])) for r in rr if 'gemm' in names[r['name']]}
        for b in source[key]['batches']:
            if actual!={tuple(f) for f in b['fingerprint'][p]}:
                mismatches.add((key,p))
    ns=sum(int(r['end'])-int(r['start']) for r in rr)
    samples[(key,p,seg['impl'])].append(ns/1e6/36)
rows=[]
for s in shapes:
    key=(s['m'],s['graph'])
    b=s['batches']; gt=sum(v['q']>256 for v in b)
    r=dict(m=key[0],graph=key[1],q_min=min(v['q'] for v in b),q_max=max(v['q'] for v in b),
           batches=len(b),large_batches=gt,padded_rows=sum(key[0]-v['q'] for v in b),calls=36*len(b),
           trace_gate_ms=sum(v['gate'] for v in b),trace_down_ms=sum(v['down'] for v in b))
    for p in ('gate','down'):
        r[p+'_match']=(key,p) not in mismatches
        for impl in 'AB':
            vs=samples[key,p,impl];assert len(vs)==5
            r[f'{p}_{impl}_us']=1000*median(vs)
        r[p+'_saved_ms']=(r[p+'_A_us']-r[p+'_B_us'])*r['calls']/1000
    rows.append(r)
with open('by-shape.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('kernel fingerprint mismatches',len(mismatches),str(mismatches)[:700])
for subset,field in [('all','batches'),('q>256','large_batches')]:
    print(subset, 'shapes',sum(r[field]>0 for r in rows),'calls per projection',36*sum(r[field] for r in rows))
    for p in ('gate','down'):
        factors=[36*r[field]/1000 for r in rows]
        a,b=[sum(r[f'{p}_{impl}_us']*f for r,f in zip(rows,factors)) for impl in 'AB']
        print(p,'A ms',a,'B ms',b,'saved ms',a-b,'reduction %',100*(a-b)/a,
              'positive-only ms',sum(max(0,r[p+'_saved_ms'])*r[field]/r['batches'] for r in rows))
    print('paired savings by round ms', [round(sum(36*r[field]*(samples[(r['m'],r['graph']),p,'A'][i]-samples[(r['m'],r['graph']),p,'B'][i]) for r in rows for p in ('gate','down')),1) for i in range(5)])
print('padding>256',sum(max(0,s['m']-b['q']) for s in shapes for b in s['batches'] if b['q']>256),'rows in',sum(s['m']>b['q']>256 for s in shapes for b in s['batches']),'batches')
print('max relative rms',max(c['relative_rms_A'] for c in choices),max(c['relative_rms_B'] for c in choices))
for r in rows[:7]:
    print({k:round(v,2) if isinstance(v,float) else v for k,v in r.items()})

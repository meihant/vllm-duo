"""Extract GEMM M via the pre-MLP row-wise RMSNorm launch (one CTA per row)."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

p = Path(sys.argv[1])
dt = np.dtype([(n,'<u8') for n in ('start','end','node')] + [(n,'<u4') for n in ('name','stream','graph','x','y','z','device','ctx')])
k = np.fromfile(p/'kernels.bin', dt)
k.sort(order='start')
names = dict((int(i),n) for i,n in (line.split('\t',1) for line in (p/'names.tsv').read_text().splitlines()))
markers = {n:np.flatnonzero(k['name']==i) for i,n in names.items() if n.startswith('h_mix_')}
groups = defaultdict(list)
for row,lo,hi in zip(csv.DictReader(open(p/'results/batches.csv')), markers['h_mix_start'],markers['h_mix_lm'],strict=True):
    ops = k[lo+1:hi]
    norms = [r for r in ops if names[r['name']]=='triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0']
    gems = [r for r in ops if 'gemm' in names[r['name']]]
    assert len(norms)==36 and len(gems)==144
    ms = {int(r['x']) for r in norms}
    graphs = {bool(r['graph']) for r in gems}
    assert len(ms)==len(graphs)==1
    m=ms.pop()
    assert m>=int(row['positions'])
    fingerprint={}
    for proj,group in [('gate',gems[2::4]),('down',gems[3::4])]:
        fingerprint[proj]=sorted({(names[r['name']],int(r['x']),int(r['y']),int(r['z'])) for r in group})
    groups[m,graphs.pop()].append(dict(id=int(row['flush_id']),q=int(row['positions']),
        gate=float(row['gate_up_ms']),down=float(row['down_ms']),fingerprint=fingerprint))
items = [dict(m=m, graph=g, batches=b) for (m,g),b in groups.items()]
items.sort(key=lambda s: -sum(b['gate']+b['down'] for b in s['batches'] if b['q']>256))
assert sum(len(s['batches']) for s in items)==323
Path('shapes.json').write_text(json.dumps(items))

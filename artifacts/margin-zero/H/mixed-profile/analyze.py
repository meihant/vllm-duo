"""Attribute CUPTI concurrent kernel activity between same-stream GPU sentinels."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

dt = np.dtype([(n, '<u8') for n in ('start', 'end', 'node')] +
              [(n, '<u4') for n in ('name', 'stream', 'graph', 'x', 'y', 'z', 'device', 'ctx')])
k = np.fromfile("kernels.bin", dt)
k.sort(order="start")
assert len(set(k['device'])) == len(set(k['ctx'])) == 1
names = {int(i): n for i,n in (l.split('\t',1) for l in Path('names.tsv').read_text().splitlines())}
marks = {n:np.flatnonzero(k['name']==i) for i,n in names.items() if n.startswith('h_mix_')}
rows = json.loads(Path('results/mixed.json').read_text())
assert all(len(marks[n]) == len(rows) == 323 for n in ('h_mix_start','h_mix_lm','h_mix_stop'))
layers = 36
sequence = ['qkv','kv_write','attention','o','gate_up','activation','down'] * layers
previous = -1
totals = Counter()
for row,lo,mid,hi in zip(rows, marks['h_mix_start'],marks['h_mix_lm'],marks['h_mix_stop']):
    assert previous < lo < mid < hi
    previous = hi
    a, b = int(k['end'][lo]), int(k['start'][hi])
    cursor = a
    ns = Counter()
    ops = []
    projections = ['qkv','o','gate_up','down']
    gemms = 0
    body_last = ''
    graph_nodes = 0
    overlap_ns = 0
    for ix in range(lo+1, hi):
        r = k[ix]; name = names[int(r['name'])]
        start, end = int(r['start']), int(r['end'])
        # Count simultaneous reported activity once, in first-start order.
        assert start < end
        start, end = max(a, start), min(b, end)
        ns['no_kernel'] += max(0, start-cursor)
        unique = max(0, end-max(start,cursor))
        overlap_ns += max(0,end-start)-unique
        cursor = max(cursor,end)
        graph_nodes += int(r['graph'] != 0)
        if ix == mid:
            cat = 'probe_marker'
        elif ix > mid:
            cat = 'lm_head'
        elif 'splitKreduce' in name:
            assert body_last in projections
            cat = body_last
        elif 'cutlass' in name and 'gemm' in name:
            cat = projections[gemms % 4]
            gemms += 1
            ops.append(cat)
        elif name == 'reshape_and_cache_kernel_flash':
            cat = 'kv_write'; ops.append(cat)
        elif name == 'kernel_unified_attention_2d':
            cat = 'attention'; ops.append(cat)
        elif 'silu' in name:
            cat = 'activation'; ops.append(cat)
        else:
            assert name.startswith(('triton_', '_ZN2at6native')), name
            cat = 'other'
        ns[cat] += unique
        body_last = cat
    ns['no_kernel'] += b - cursor
    assert ops == sequence and gemms == 4*layers, row
    assert sum(ns.values()) == b-a
    ns['forward'] = b-a
    for n,v in ns.items():
        row[n+'_ms'] = v / 1e6
    row['overlap_ms'] = overlap_ns/1e6
    # CUPTI activity timestamps and cuptiGetTimestamp share a clock domain.
    row['gpu_head_to_commit_ms'] = (row['committed_ns'] - int(k['end'][mid])) / 1e6
    row['gpu_forward_end_to_commit_ms'] = (row['committed_ns'] - int(k['start'][hi])) / 1e6
    assert 0 <= row['gpu_forward_end_to_commit_ms'] <= row['gpu_head_to_commit_ms']
    row['graph_nodes'] = graph_nodes
    row['head_to_commit_wall_ms'] = (row['committed_ns'] - row['lm_entry_ns']) / 1e6
    row['after_runner_wall_ms'] = (row['committed_ns'] - row['runner_return_ns']) / 1e6
    assert row['head_to_commit_wall_ms'] >= row['after_runner_wall_ms'] >= 0
    totals.update(ns)
with open('results/batches.csv','w') as f:
    cols = ['flush_id','rows','positions','max_q','median_context','max_context','event_ms','forward_ms',
            'graph_nodes','overlap_ms','qkv_ms','kv_write_ms','attention_ms','o_ms','gate_up_ms','activation_ms','down_ms',
            'other_ms','lm_head_ms','no_kernel_ms','probe_marker_ms','gpu_head_to_commit_ms','gpu_forward_end_to_commit_ms','head_to_commit_wall_ms','after_runner_wall_ms']
    w = csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
print('kernels captured',len(k),'graph nodes across full run',np.count_nonzero(k['graph']))
print('mixed batches',len(rows),'rows',sum(r['rows'] for r in rows),'positions',sum(r['positions'] for r in rows))
for name,n in totals.items():
    print(name,round(n/1e6,3),round(100*n/totals['forward'],4))
for col in ('event_ms','head_to_commit_wall_ms','after_runner_wall_ms','graph_nodes','overlap_ms','gpu_head_to_commit_ms','gpu_forward_end_to_commit_ms'):
    print(col,sum(row[col] for row in rows))
for low,high in ((0,64),(64,256),(256,1024),(1024,8192)):
    group = [r for r in rows if low < r['positions'] <= high]
    print('positions',low+1,high,len(group),'MLP GEMM ms',round(sum(r['gate_up_ms']+r['down_ms'] for r in group),2))

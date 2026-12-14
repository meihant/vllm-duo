"""Join the top five execution histories to the allocator, resume and cleanup records."""
import csv, gzip, json
from collections import defaultdict
from summarize import rows, read, runs


def build():
    for audit in sorted(runs.glob('*/audit.json')):
        d=audit.parent
        summary=read(audit)
        if summary['first'] is None:
            continue
        selected={x['rid']:x for x in summary['top5']}
        events=defaultdict(list)
        def add(rid, step, kind, values):
            if rid in selected:
                events[step].append((rid,kind,values))
        for f in rows(d/'failures.jsonl'):
            add(f['trigger'],f['step'],'allocation_failed',f)
        for ev in rows(d/'evictions.jsonl'):
            add(ev['rid'],ev['step'],'preempt',ev)
            add(ev['rid'],ev['restored'],'resume',dict(previous=ev['step'],ordinal=ev['ordinal']))
        with gzip.open(d/'top5.jsonl.gz','rt') as f:
            for text in f:
                x=json.loads(text)
                add(x['rid'],x['step'],x['model'],[x['start'],x['end']])
        for x in rows(d/'finished.jsonl'):
            add(x['rid'],x['step'],'finish',x)
        with gzip.open(d/'steps.csv.gz','rt') as f, gzip.GzipFile(d/'timeline.jsonl.gz','wb',mtime=0) as z:
            for s in csv.DictReader(f):
                step=int(s['step'])
                for rid,kind,detail in events.pop(step,()):
                    row=dict(step=step,id=selected[rid]['id'],rid=rid,kind=kind,detail=detail,
                             free_after_schedule=[int(s['small_free']),int(s['large_free'])])
                    z.write((json.dumps(row,separators=(',',':'))+'\n').encode())
        assert not events
if __name__=='__main__':build()

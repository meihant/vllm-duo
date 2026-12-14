"""Run inside phase2 to export validated compact results without raw profiler arrays."""
import json,gzip,hashlib,shutil
from pathlib import Path
from diff import rows

def read(f):return json.loads(f.read_text())
def stage(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)
root=Path('export')
for src in [*Path('cases').glob('*'),*Path('diffs').glob('*'),Path('history.json')]:
    stage(src,root/src)
base=Path('../kv_lab/runs')
for label in ['A.1','P.1','F.1','F.2','F.3','P8.1','P8.2','P8.3','A.2','A.3','P.2','P.3']:
    for key in ('result.json','questions.jsonl','config.json'):
        stage(base/label/key,root/'prior'/label/key)
for label in ('F.1','F.2'):
    with (base/label/'tokens.jsonl').open('rb') as src,gzip.GzipFile(root/'prior'/label/'tokens.jsonl.gz','wb',mtime=0) as out:
        shutil.copyfileobj(src,out)
gold=rows(base/'A.1/questions.jsonl')
for d in sorted(Path('runs').glob('*')):
    if not (d/'result.json').exists():continue
    r=read(d/'result.json')
    if '.short' not in d.name:
        q=rows(d/'questions.jsonl')
        assert len(q)==256 and [x['id'] for x in q]==[x['id'] for x in gold]
        assert sum(x['output_len'] for x in q)==r['output']
        assert r['initial']==r['final']['free']
        for k in r['T']:assert r['T'][k]==r['U'][k]+r['R'].get(k,0)
        if 'replay' in d.name:
            assert r['output']==771875
            for a,b in zip(q,gold):
                assert a['token_sha']==b['token_sha'] and a['correct']==b['correct']
                if 'small' in r['T']:assert a['route_sha']==b['route_sha']
        if d.name.startswith(('P8.','F.replay.')):assert r['N']==0
        if d.name=='F-cap.replay.1':
            a=read(Path('runs/A.replay.1/result.json'))
            print('capacity matched, schedule equal?',a['plan_hash']==r['plan_hash'])
            assert r['initial']==a['initial']
        print(d.name,r['N'],r['output'],round(r['tps'],2),r['logical'],r['plan_hash'][:10])
    for f in d.iterdir():
        if f.name in {'result.json','config.json','questions.jsonl','scales.json','window.json','windows.json','steps.csv.gz','account.json','batches.csv.gz','edges.csv.gz','oracle.json','timeline.csv.gz','buckets.json','boundary.csv'}:
            stage(f,root/f)


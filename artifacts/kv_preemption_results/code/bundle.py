"""Stage validated metrics only. Excludes weights, unrelated logs and raw profiler binaries."""
from pathlib import Path
import sys,shutil,json,hashlib,subprocess,gzip
import verify

def copy(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest)

def main():
    verify.main()
    for name in ['cpu.txt','lengths.jsonl','selection.json','decisions.jsonl']:
        if Path(name).exists():copy(Path(name),Path('export')/name)
    for d in sorted(Path('runs').iterdir()):
        if not (d/'result.json').exists() and not (d/'failed.txt').exists():continue
        stage=Path('export')/d
        for f in d.iterdir():
            if f.name in ('config.json','result.json','evictions.jsonl','questions.jsonl','comparison.json','audit.json',
                          'steps.csv.gz','delays.jsonl','first_window.jsonl','failures.jsonl','finished.jsonl','top5.jsonl.gz',
                          'host.json','kernels.json','cancel.json','failed.txt','large_failure.jsonl','window.json'):
                copy(f,stage/f.name)
        if not (d/'result.json').exists():continue
        for name in ['power.csv']+(['tokens.jsonl'] if d.name=='A.1' else []):
            with (d/name).open('rb') as src,gzip.GzipFile(stage/(name+'.gz'),'wb',compresslevel=5,mtime=0) as dst:
                shutil.copyfileobj(src,dst)
        if (d/'intervals.csv.gz').exists():
            sums={}
            high={}
            with gzip.open(d/'intervals.csv.gz','rt') as stream:
                next(stream)
                for line in stream:
                    step,k,rid,start,end,repeat=line.strip().split(',')
                    i,j=int(start),int(end)
                    prior=high.get((k,rid),0)
                    assert 0<=i<=prior and i<j and min(j,prior)-i==int(repeat)
                    high[k,rid]=max(j,prior)
                    counts=sums.setdefault(k,[0,0,0])
                    counts[0]+=j-i
                    counts[1]+=max(0,j-prior)
                    counts[2]+=int(repeat)
            r=verify.read(d/'result.json')
            assert all([r[t].get(k,0) for t in ['T','U','R']]==v for k,v in sums.items())
            (stage/'union_check.json').write_text(json.dumps(dict(T_U_R=sums,interval_sha=hashlib.sha256((d/'intervals.csv.gz').read_bytes()).hexdigest()),indent=2))
            if d.name=='A.diag' or d.name=='stress.diag' or (Path('selection.json').exists() and d.name==verify.read(Path('selection.json'))['best']+'.diag'):
                copy(d/'intervals.csv.gz',stage/'intervals.csv.gz')
    print('Packaged into export/')
if __name__=='__main__':main()

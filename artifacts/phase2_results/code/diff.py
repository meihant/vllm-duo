import json,gzip,sys,numpy as np,collections
from pathlib import Path
def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines()]
def first(a,b):
    return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x!=y),None if len(a)==len(b) else min(len(a),len(b))+1)
def offline():
    d=Path('../kv_lab/runs')
    qs=rows(d/'F.1/questions.jsonl')
    a,b=[rows(d/('F.'+i)/'tokens.jsonl') for i in ('1','2')]
    diffs=[]
    total=flips=0
    for i,(u,v) in enumerate(zip(a,b)):
        x,y=bytes.fromhex(u['actions']),bytes.fromhex(v['actions'])
        n=first(u['tokens'],v['tokens'])
        m=first(x,y)
        flips+=sum(p!=q for p,q in zip(x[:n],y[:n]))
        total+=n
        diffs.append(dict(i=i,id=qs[i]['id'],token=n,action=m,values=[u['tokens'][n-1],v['tokens'][n-1]],routes=[x[n-1],y[n-1]]))
    data=dict(first=min(diffs,key=lambda x:x['token']),pct=np.percentile([x['token'] for x in diffs],[0,50,90]).tolist(),common_prefix=[flips,total],all=diffs)
    print('history', {k:v for k,v in data.items() if k!='all'})
    Path('history.json').write_text(json.dumps(data))
def read(run):
    name,i=run.split(':')
    with gzip.open(Path('runs')/name/('trace'+i+'.jsonl.gz'),'rt') as f:return [json.loads(l) for l in f]
def compare(a,b):
    A,B=read(a),read(b)
    lookup={(y['model'],r['i'],r['idx']):(y,j,r) for y in B for j,r in enumerate(y['rows'])}
    seen={}
    cnt=collections.Counter()
    def note(k,x,y,u,v,i,j):
        if k not in seen:
            seen[k]=dict(model=x['model'],steps=[x['step'],y['step']],shapes=[x['shape'],y['shape']],indices=[i,j],pair=[u,v])
    for x,y in zip(A,B):
        if (x['model'],x['shape'],[(r['i'],r['idx'],r['pos']) for r in x['rows']])!=(y['model'],y['shape'],[(r['i'],r['idx'],r['pos']) for r in y['rows']]):
            note('plan',x,y,None,None,0,0)
        for i,u in enumerate(x['rows']):
            item=lookup.get((x['model'],u['i'],u['idx']))
            if not item:continue
            other,j,v=item
            if u['prefix']!=v['prefix']:continue
            cnt[x['model']]+=1
            for k in ('raw','score','intended','sample','commit','pages','kv'):
                if u.get(k)!=v.get(k):
                    cnt[k]+=1
                    note(k,x,other,u,v,i,j)
                    if k in ('raw','score'):note('numeric',x,other,u,v,i,j)
                    if k=='commit' and u[k]!=None and v[k]!=None:note('both_committed',x,other,u,v,i,j)
    def commits(A):
        return {(r['i'],r['idx']):(x,r) for x in A for r in x['rows'] if r['commit']!=None}
    aa,bb=commits(A),commits(B)
    for key,(x,r) in aa.items():
        if key in bb and bb[key][1]['commit']!=r['commit']:
            note('output',x,bb[key][0],r,bb[key][1],0,0)
            break
    print(a,b,dict(cnt),{k:(v['steps'],v['model'],v['pair'][0]['id'] if v['pair'][0] else None) for k,v in seen.items()})
    name=(a+'_'+b).replace(':','-')
    Path('diffs').mkdir(exist_ok=True)
    (Path('diffs')/(name+'.json')).write_text(json.dumps(dict(a=a,b=b,counts=cnt,first=seen),indent=1))
if __name__=='__main__':
    if len(sys.argv)==1:offline()
    else:compare(*sys.argv[1:])


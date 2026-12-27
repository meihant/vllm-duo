import json,sys
from pathlib import Path
def summarize(files):
    bins=['0','1-3','4-7','8-15','16-31','32-63','64+']
    hist={s:dict(calls=0,g=0,inputs=0) for s in bins}
    n=tok=total=hits=never=0
    tails=[];ms=0; nf=0;wall=0;wait=[];allrows=[]
    for path in files:
        d=json.loads(path.read_text());wall+=d['elapsed']
        rows={x['rid']:x for x in d['rows']}
        last={r:0 for r in rows}
        for f in d['flushes']:
            ms+=f['ms'];nf+=1
            for x in f['calls']:
                rid=x['rid'];g=x['g'];c=x['c'];P=x['P'];i=x['i']
                assert last[rid]==c and x['n']==P+i and rows[rid]['acts'][i]
                last[rid]=x['n'];wait.append(x['wait'])
                assert g==max(0,P+i-1-max(c,P))
                z=hist[bins[sum(g>=edge for edge in (1,4,8,16,32,64))]]
                z['calls']+=1;z['g']+=g;z['inputs']+=x['n']-c
                hits+=1;total+=g
        for x in rows.values():
            n+=1;tok+=len(x['ids']);never+=int(not any(x['acts']))
            tails.append(x['acts'][::-1].index(1) if any(x['acts']) else len(x['ids']))
            assert x['large']==last[x['rid']]
            allrows.append(dict(id=x['id'],P=x['P'],tokens=len(x['ids']),large=x['large'],switches=sum(x['acts']),tail=tails[-1],finish=x['finish']))
    for s,z in hist.items():
        z['call_frac']=z['calls']/hits if hits else None
        z['g_frac']=z['g']/total if total else None
    return dict(questions=n,tokens=tok,large_inputs=sum(z['inputs'] for z in hist.values()),calls=hits,g=total,never=never,tail=tails,flushes=nf,flush_ms=ms,wall=wall,max_wait=max(wait or [0]),bins=hist,requests=allrows)
if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'cal'
    data=summarize(sorted(Path('out/D',name).glob('*.json')))
    Path(name+'_gap.json').write_text(json.dumps(data,indent=1))
    print({k:v for k,v in data.items() if k not in ('requests','tail')})

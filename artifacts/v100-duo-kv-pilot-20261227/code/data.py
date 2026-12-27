from pathlib import Path
import json,hashlib,random,re
from collections import defaultdict
import pyarrow.parquet as pq
from transformers import AutoTokenizer
def sha(s):return hashlib.sha256(re.sub(r'\s+',' ',s.strip().casefold()).encode()).hexdigest()
def make():
    old=list(map(json.loads,Path('duo/artifacts/phase2_results/sample.jsonl').read_text().splitlines()))
    ids={str(r['id']) for r in old}
    seen={sha(r['problem'].split('\nA.')[0]) for r in old}
    cats=defaultdict(list)
    for x in pq.read_table('test.parquet').to_pylist():
        q=x['question'].strip()
        h=sha(q)
        if str(x['question_id']) in ids or h in seen:continue
        seen.add(h)
        problem=q+'\n'+'\n'.join(f'{chr(65+i)}) {a}' for i,a in enumerate(x['options']))+'\nEnd your response with "The answer is (X)" where X is the correct option letter.'
        cats[x['category']].append(dict(id=str(x['question_id']),task='mmlu_pro',question=q,hash=h,problem=problem,category=x['category'],verifier=dict(answer=x['answer'])))
    rng=random.Random(42)
    for v in cats.values():rng.shuffle(v)
    tok=AutoTokenizer.from_pretrained('../models/Qwen3-0.6B')
    def length(s):
        return len(tok.apply_chat_template([dict(role='user',content=s)],tokenize=True,add_generation_prompt=True,enable_thinking=True))
    splits={};skip=0
    for part,n in [('cal',64),('dev',64),('test',128)]:
        rows=[]
        while len(rows)<n:
            keys=sorted(cats);rng.shuffle(keys)
            for k in keys:
                x=cats[k].pop()
                x['P']=length(x['problem'])
                if x['P']>3584:skip+=1;continue
                rows.append(x)
                if len(rows)==n:break
        splits[part]=rows
    for size in [3500,7500]:
        for part,n,seed in [('cal',4,200),('dev',32,400),('test',64,800)]:
            rng=random.Random(size+seed)
            rows=[]
            for i in range(n):
                keys=rng.sample(range(100000,999999),900)
                vals=rng.sample(range(1000,9999),900)
                lines=[f'K{k} = {v}\n' for k,v in zip(keys,vals)]
                lo,hi=0,len(keys)
                while hi-lo>1:
                    mid=(lo+hi)//2
                    if len(tok.encode(''.join(lines[:mid])))>size-95:hi=mid
                    else:lo=mid
                j=int(lo*(.04+.45*(i%3)))
                problem='Lookup table of unique codes.\n'+''.join(lines[:lo])+f'\nLook up K{keys[j]}. Copy its exact four digit value. Give only the digits in the final answer. Keep reasoning very short.'
                rows.append(dict(id=f'{part}-{size}-{i}',hash=sha(problem),task='lookup',problem=problem,P=length(problem),zone=i%3,distance=len(tok.encode(problem.split(lines[j])[1])),verifier=dict(answer=str(vals[j]))))
            splits[part+str(size)]=rows
    allrows=sum(splits.values(),[])
    for f in ('id','hash'):assert len(set(r[f] for r in allrows))==len(allrows)
    Path('data').mkdir(exist_ok=True)
    for name,rows in splits.items():
        print(name,len(rows),min(x['P'] for x in rows),max(x['P'] for x in rows),flush=True)
        Path('data/'+name+'.json').write_text(json.dumps(rows))
    Path('split.json').write_text(json.dumps(dict(excluded_old=len(old),over_limit=skip,sets={k:[{a:b for a,b in r.items() if a not in ('problem','question','verifier')} for r in v] for k,v in splits.items()}),indent=1))
if __name__=='__main__':make()

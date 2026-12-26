from pathlib import Path
import json,hashlib,re,unicodedata
from transformers import AutoTokenizer
from tools.canary.decoding import prepare
def read(p):return [json.loads(l) for l in open(p) if l.strip()]
def stem(r):return ''.join(unicodedata.normalize('NFKC',re.split(r'\nA[.)]',r['problem'])[0]).lower().split())
formal=read('base/artifacts/phase2_results/sample.jsonl')
assert len(formal)==len({str(r['id']) for r in formal})==256
used={stem(r) for r in formal}
ids={str(r['id']) for r in formal}
dev=[]
for r in sorted(read('../canary-src/mmlu.jsonl'),key=lambda r: hashlib.sha256(f"duo42/{r['id']}".encode()).digest()):
    if str(r['id']) in ids or stem(r) in used:continue
    dev.append(r);ids.add(str(r['id']));used.add(stem(r))
    if len(dev)==256:break
assert len(dev)==256 and not {stem(r) for r in dev}&{stem(r) for r in formal}
t=AutoTokenizer.from_pretrained('../models/Qwen3-0.6B')
assert t.get_vocab()==AutoTokenizer.from_pretrained('../models/Qwen3-8B').get_vocab()
for name,rows in [('dev',dev),('formal',formal),('warm',dev)]:
    prompts,_=prepare(rows,t)
    for p,r in zip(prompts,rows):r.update(p)
    print(name,len(rows),sum(len(p['prompt_token_ids']) for p in prompts))
    Path('splits/'+name+'.json').write_text(json.dumps(rows,ensure_ascii=False))
    Path('splits/'+name+'.ids').write_text(json.dumps([r['id'] for r in rows]))

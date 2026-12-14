import duckdb,json
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained('../models/Qwen3-0.6B')
rows=duckdb.sql("select question_id,question,options,answer from 'test.parquet'").fetchall()
with open('mmlu.jsonl','w') as f:
 for nr,q,opt,ans in rows:
  p=q+'\n'+'\n'.join(chr(65+i)+'. '+v for i,v in enumerate(opt))+'\nEnd your response with "The answer is (X)" where X is the correct option letter.'
  f.write(json.dumps(dict(id=nr,problem=p,verifier={'answer':ans}))+'\n')
lengths=[len(t.apply_chat_template([{'role':'user','content':json.loads(r)['problem']}],add_generation_prompt=True,enable_thinking=True)) for r in open('mmlu.jsonl')]
print(len(lengths),min(lengths),max(lengths),sum(lengths[:512]), lengths[:20])

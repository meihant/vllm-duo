"""Score changed live outputs with the repository's GSM8K numerical extractor."""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import sys

import regex

root = Path(__file__).resolve().parent
repo = root.parents[3]
scorer = repo / "tests/evals/gsm8k/gsm8k_eval.py"
source = scorer.read_text()
# Load the exact scoring function without starting an inference server or
# importing the HTTP evaluation harness and its optional dependencies.
module = ast.parse(source)
module.body = [node for node in module.body
               if (isinstance(node, ast.FunctionDef) and node.name == "get_answer_value")
               or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == "INVALID")]
scope = {"ast": ast, "re": regex}
exec(compile(module, str(scorer), "exec"), scope)
score = scope["get_answer_value"]
test = Path(sys.argv[1])
examples = list(map(json.loads, test.read_text().splitlines()))
questions = json.loads((root.parents[1] / "questions.json").read_text())
assert questions == [r["question"] for r in examples[:512]]

def live(group):
    path = root / "raw" / group / "results"
    run = json.loads((path / f"record{group}.json").read_text())
    last = json.loads((root.parent / 'raw' / group / 'results' / f'diag{group}.json').read_text())
    for key in ('input_sha256','request_token_sha256','request_route_sha256','tokens','large_commits'):
        assert run[key] == last[key], key
    with gzip.open(path / 'text.json.gz', 'rt') as file:
        text = json.load(file)
    assert len(text) == 512
    return run['request_token_sha256'], text

h,ht = live('H')
i,it = live('I')
rows = []
for idx,(a,b) in enumerate(zip(h,i)):
    if a == b:
        assert ht[idx] == it[idx]
        continue
    gold = score(examples[idx]['answer'])
    assert gold != scope['INVALID']
    rows.append(dict(test_index=idx, gold=gold, H=score(ht[idx]), I=score(it[idx])))
assert len(rows) == 9
gain = sum(r['H'] != r['gold'] == r['I'] for r in rows)
loss = sum(r['H'] == r['gold'] != r['I'] for r in rows)
print(json.dumps(dict(rows=rows,wrong_to_right=gain,right_to_wrong=loss,
                      net_correct=gain-loss,delta_percentage_points=100*(gain-loss)/512,
                      unchanged_correct=sum(r['H']==r['I']==r['gold'] for r in rows),
                      unchanged_wrong=sum(r['H']!=r['gold'] and r['I']!=r['gold'] for r in rows),
                      test_sha256=hashlib.sha256(test.read_bytes()).hexdigest()),indent=2))

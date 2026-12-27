"""Independent A quality retry. Keep the frozen candidate list and the original runtime unchanged."""
from pathlib import Path
import json,sys
import torch
from safetensors import safe_open
from transformers import AutoConfig,AutoModelForCausalLM
import quality as q

def stream8(check=False):
    root=Path('../models/Qwen3-8B')
    config=AutoConfig.from_pretrained(root,local_files_only=True)
    with torch.device('meta'):
        net=AutoModelForCausalLM.from_config(config,dtype=torch.float16)
    net.model.rotary_emb=type(net.model.rotary_emb)(config,device='cpu')
    weights=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    state=net.state_dict()
    assert set(state)==set(weights)
    assert all(not t.is_meta for t in net.buffers())
    for part in sorted(set(weights.values())):
        with safe_open(root/part,framework='pt',device='cpu') as f:
            assert set(f.keys())=={k for k,v in weights.items() if v==part}
            for k in f.keys():
                assert list(state[k].shape)==f.get_slice(k).get_shape()
                if not check:
                    state[k]=f.get_tensor(k).to(device='cuda',dtype=torch.float16)
        print('verified' if check else 'loaded',part,flush=True)
    if check:return
    net.load_state_dict(state,strict=True,assign=True)
    net.model.rotary_emb.to('cuda')
    assert all(p.is_cuda and p.dtype==torch.float16 for p in net.parameters())
    assert all(b.is_cuda for b in net.buffers())
    return net.eval()

if __name__=='__main__':
    if '--check' in sys.argv:
        stream8(True)
        sys.exit(0)
    assert len(q.records('dev'))==64
    assert q.sha('ridge.pt')==q.read('fit.json')['sha256']
    orig=q.model
    q.model=lambda name:stream8() if name=='8B' else orig(name)
    sys.argv=['quality.py','A','dev']
    q.main()
    assert len(list(Path('fixed/A/dev').glob('*.json')))==64
    import policy
    metrics=policy.stats('dev')
    assert metrics['A']
    print('complete',list(metrics['A']))

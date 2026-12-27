import torch,random
from transformers import Qwen3Config,Qwen3ForCausalLM
import quality as q
from pathlib import Path
from types import SimpleNamespace
torch.set_num_threads(3)
q.cuda=lambda x:torch.tensor(x,dtype=torch.long)
from tools.evaluation import load_checkpoint
def check():
    head,_=load_checkpoint('native_three_margin.pt')
    c=Qwen3Config(hidden_size=1024,intermediate_size=1024,num_hidden_layers=1,num_attention_heads=16,num_key_value_heads=8,head_dim=128,vocab_size=1000,rope_theta=1000000.)
    net=Qwen3ForCausalLM(c).eval()
    x=torch.randint(0,1000,(1,537))
    r=dict(prompt=x[0,:200].tolist(),ids=x[0,200:].tolist()+[1],P=200)
    baseline=net.model(x,use_cache=False).last_hidden_state[0]
    h,kv=q.forward(net,r,capture=torch.arange(200,537))
    print('HF max error',float((h-baseline).abs().max()))
    assert torch.allclose(h,baseline,atol=3e-5)
    oracle,_=q.forward(net,r,replace=(torch.arange(200,537),kv))
    assert torch.equal(oracle,h)
    mask=torch.zeros((1,8),dtype=torch.bool)
    win,_=q.forward(net,r,heads=mask)
    assert torch.allclose(win[:512],h[:512],atol=1e-5) and not torch.equal(win[-1],h[-1])
    v=q.compare(net,h,win,torch.arange(500,537),head)
    print('window last',v[-1])
    assert q.gaps(dict(P=5,acts=[1,1,0,0,1,0]))==[(5,0,4),(5,0,5),(6,2,8)]
    print('PASS')
check()

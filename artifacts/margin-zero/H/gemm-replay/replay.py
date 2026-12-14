import ctypes as C
import json
from pathlib import Path
from statistics import median
import torch
import triton
import triton.language as tl
from safetensors import safe_open

@triton.jit
def replay_begin(x):
    tl.store(x,1)

@triton.jit
def replay_end(x):
    tl.store(x,2)

shapes=json.loads(Path('shapes.json').read_text())
root=Path('/root/autodl-tmp/models/Qwen3-8B')
files=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
weights={'gate':[],'down':[]}
for layer in range(36):
    def get(proj):
        key=f'model.layers.{layer}.mlp.{proj}_proj.weight'
        with safe_open(root/files[key], framework='pt') as f:
            return f.get_tensor(key).to(device='cuda',dtype=torch.float16)
    weights['gate'].append(torch.cat([get('gate'),get('up')],dim=0))
    weights['down'].append(get('down'))
torch.manual_seed(17)
torch.backends.cuda.matmul.allow_tf32=False
lt=C.CDLL(str(Path('lt.so').resolve()))
P=C.c_void_p
lt.plan_lt.argtypes=[C.c_int,C.c_int,C.c_int,C.c_size_t,C.POINTER(C.c_int)]
lt.plan_lt.restype=P
lt.run_lt.argtypes=[P,C.c_int,P,P,P,P,C.c_size_t,P]
lt.algo_id.argtypes=[P,C.c_int]
lt.init_lt()
ws=torch.empty(32<<20,device='cuda',dtype=torch.uint8)
stream=torch.cuda.Stream()
torch.cuda.synchronize()
torch.cuda.set_stream(stream)
mark=torch.zeros(1,device='cuda',dtype=torch.int32)
replay_begin[(1,)](mark)
replay_end[(1,)](mark)
torch.cuda.synchronize()
activity=C.CDLL(str(Path('activity.so').resolve()))
activity.finish_trace.restype=C.c_size_t
activity.start_trace()
segments=[]
measurements=[]
for si,shape in enumerate(shapes):
    m=shape['m']
    for proj in ('gate','down'):
        wt=weights[proj]
        n,k=wt[0].shape
        x=torch.randn(m,k,device='cuda',dtype=torch.float16)
        y=torch.empty(m,n,device='cuda',dtype=torch.float16)
        count=C.c_int()
        plan=lt.plan_lt(m,n,k,ws.numel(),C.byref(count))
        assert count.value
        trans=[w.T for w in wt]
        args=[(w.data_ptr(),x.data_ptr(),y.data_ptr(),ws.data_ptr(),ws.numel(),stream.cuda_stream) for w in wt]
        def call(idx,layer):
            if idx==-1:
                torch.mm(x,trans[layer],out=y)
                return True
            return lt.run_lt(plan,idx,*args[layer])==0

        # Calibrate eligible Lt heuristics on eight different real layers; choose before A/B measurement.
        trials={}
        for turn in range(3):
            for idx in (range(count.value) if turn!=1 else reversed(range(count.value))):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                ok=all(call(idx,l) for l in range(turn*8,(turn+1)*8))
                b.record();b.synchronize()
                if ok: trials.setdefault(idx,[]).append(a.elapsed_time(b))
        best=min((i for i,v in trials.items() if len(v)==3),key=lambda i:median(trials[i]))
        # Check the actual B algorithm against FP32 reference values, including the tail row/column.
        rows=torch.tensor(sorted({0,m//2,m-1}),device='cuda')
        cols=torch.linspace(0,n-1,65,device='cuda').long()
        sample_layer=si%36
        ref=x[rows].float() @ wt[sample_layer][cols].float().T
        errs=[]
        for idx in (-1,best):
            assert call(idx,sample_layer)
            diff=y[rows[:,None],cols].float()-ref
            relative=(diff.norm()/ref.norm()).item()
            assert torch.isfinite(diff).all() and relative < 0.005,(proj,m,idx,relative)
            errs.append(relative)
        graphs={}
        def sweep(idx):
            for layer in range(36):
                assert call(idx,layer)
        for idx in (-1,best):
            sweep(idx)
            if shape['graph']:
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    sweep(idx)
                graphs[idx]=g
                g.replay()
        stream.synchronize()
        for turn in range(5):
            for impl in (('A','B') if (turn+si)%2==0 else ('B','A')):
                idx=-1 if impl=='A' else best
                replay_begin[(1,)](mark)
                if shape['graph']: graphs[idx].replay()
                else: sweep(idx)
                replay_end[(1,)](mark)
                segments.append(dict(m=m,graph=shape['graph'],proj=proj,turn=turn,impl=impl))
        stream.synchronize()
        graphs.clear()
        measurements.append(dict(m=m,graph=shape['graph'],proj=proj,lt_rank=best,lt_id=lt.algo_id(plan,best),
                                 candidates=count.value,relative_rms_A=errs[0],relative_rms_B=errs[1]))
    if si%10==0: print(si+1,'/',len(shapes),'M',m,flush=True)
assert activity.finish_trace()==0
Path('segments.json').write_text(json.dumps(segments))
Path('choices.json').write_text(json.dumps(measurements))
print('Complete')

from types import SimpleNamespace as N
import torch, pytest
from vllm.v1.worker.gpu_input_batch import InputBatch,CachedRequestState
from vllm import SamplingParams
from vllm_dual.incremental_penalty import IncrementalPenalty
from vllm_dual.trials import Policy,Shared,candidates

def batch(device='cuda'):
    b=InputBatch(4,128,512,torch.device(device),False,32,[16],[16])
    b.exp_skip=True
    b.prompt_guard=lambda: True
    b.reuse_token_ids=True
    return b
def req(name,rep=1.15,freq=0.):
    return CachedRequestState(name,[2]*15,[],SamplingParams(temperature=0,repetition_penalty=rep,frequency_penalty=freq),None,None,([1,2,3,4],),0,[])

@pytest.mark.parametrize('shared',[False,True])
def test_reentry(shared):
    b=batch()
    if shared:b.shared=Shared(128)
    a,z=req('a'),req('z')
    b.add_request(a);b.add_request(z);b.refresh_metadata()
    assert b.sampling_metadata.prompt_token_ids is None and not b.sampling_metadata.no_penalties
    for i in range(34):
        b.remove_request('a');b.condense();b.refresh_metadata()
        a.output_token_ids.append(i%29)
        if shared:b.shared.commit(a,i%29)
        if i==15:
            a._packed_prefix=None
            if shared:b.shared.release('a')
        b.add_request(a); b.refresh_metadata()
        assert b.token_ids_cpu[b.req_id_to_index['a'],:a.num_tokens].tolist()==a.prompt_token_ids+a.output_token_ids
        if shared:
            p=req('a'); p.prompt_token_ids+=a.output_token_ids
            assert b.shared.view(p).tolist()==a.prompt_token_ids+a.output_token_ids
    b.remove_request('a');b.condense();b.refresh_metadata()
    if shared:b.shared.release('a')
    a.prompt_token_ids=[3]*15;a.output_token_ids=[4]*34
    b.add_request(a)
    assert b.token_ids_cpu[b.req_id_to_index['a'],:49].tolist()==[3]*15+[4]*34
    if shared:
        b.shared.release('a')
        with pytest.raises(KeyError):b.shared.commit(a,4)

@pytest.mark.parametrize("rep,freq",[(1.,0.),(1.15,.2)])
def test_mixed(rep,freq):
    b=batch(); b.add_request(req('x')); b.refresh_metadata()
    assert b.sampling_metadata.prompt_token_ids is None
    b.add_request(req('y',rep,freq)); b.refresh_metadata()
    assert b.sampling_metadata.prompt_token_ids is not None
    b.swap_states(0,1); b.remove_request('y'); b.condense(); b.refresh_metadata()
    assert b.sampling_metadata.prompt_token_ids is None
    b.prompt_guard=lambda:False;b.refresh_metadata()
    assert b.sampling_metadata.prompt_token_ids is not None
    b.remove_request('x');b.condense(); b.add_request(req('z',1.));b.refresh_metadata()
    assert b.sampling_metadata.no_penalties

def test_accepted_logits():
    a,z=req("a"),req("z")
    public=N(requests=dict(a=a,z=z))
    penalty=IncrementalPenalty(public,2,include_prompt=False)
    for i in range(20):
        ids=['a','z'][::1 if i%2 else -1]
        x=torch.tensor([[1.,-2.,2.1,2.,-4.]]*2,device='cuda')
        ref=x.clone()
        p=torch.full((2,),1.15,device='cuda')
        for row,rid in enumerate(ids):
            for j in set(public.requests[rid].output_token_ids):
                ref[row,j]=ref[row,j]/1.15 if ref[row,j]>0 else ref[row,j]*1.15
        out=penalty.apply(x,ids,p)
        torch.testing.assert_close(out,ref)
        assert torch.equal(out.argmax(-1),ref.argmax(-1))
        a.output_token_ids.append((i+2)%5);z.output_token_ids.append(1)
        if i==6:a.output_token_ids=[4]*len(a.output_token_ids)

def test_policy(tmp_path):
    p=tmp_path/'cost.json';p.write_text('{}')
    f=Policy(p)
    s=N(running=[N(num_tokens=256)]*20,draining_large=False,pending_large={'x':1},max_num_scheduled_tokens=512,dual_model_config=N(queued_wait_rounds=2,queued_flush_positions=128))
    assert not f.flush(s,32,0,False) and f.flush(s,32,3,False) and f.flush(s,32,0,True)
    s.running=s.running[:3];assert f.flush(s,32,0,False)
    w=N(model_runner=N(input_batch=N(req_ids=['x','y']),requests=dict(x=req('x'),y=req('y'))))
    before=candidates(w,{('y',1)})
    w.model_runner.requests['x'].block_ids[0].append(9)
    assert before!=candidates(w,{('y',1)}) and len(before)==1

@pytest.mark.parametrize('packed,skip',[(False,False),(True,False),(False,True),(True,True)])
def test_switch_independence(packed,skip):
    from vllm_dual.config import DualModelConfig
    c=DualModelConfig(enabled=True,mode='lazy',queue_large=True,sync_forward_enabled=True,
       router_type='canary_native_three_margin',router_source='canary',router_checkpoint='head.pt',
       exp_small_packed_history=packed,exp_skip_prompt=skip)
    restored=DualModelConfig.from_additional_config({'dual_model':c.to_dict()})
    assert restored==c and c.reuse_packed_history
    for large in (True,False):
        b=batch('cpu')
        b.reuse_token_ids=large or restored.exp_small_packed_history
        b.exp_skip=restored.exp_skip_prompt
        r=req('one'); b.add_request(r); b.refresh_metadata()
        assert hasattr(r,'_packed_prefix')==(large or packed)
        assert (b.sampling_metadata.prompt_token_ids is None)==skip
        assert not b.sampling_metadata.no_penalties

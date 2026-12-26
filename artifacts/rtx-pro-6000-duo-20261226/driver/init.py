from common import *
def main():
    import importlib.metadata
    assert hashfile('base/artifacts/phase2_results/sample.jsonl')=='51dfa519522d96a9bf2e7ee2116397ced45e7637334832ff95d0d6e23826e481'
    files=manifests()
    source={'duo':'1b29066699eda5e63bf392a05fec86d7092e8af1','canary':'ed15dc2eebe5b14a83eb62a2bc7b7e4d8b2f5258','main':'8dbfc39b14d37a939c7cbf8f4da06ed647dd8ed7','previous_canary':'771b953b4ee35eefbfe40a6785c3df7b0c024d29','previous_duo':'server checkout without git, older .pth override removed only in experiment'}
    inventory=dict(files=files,code_hash=digest(files),sources=source,weights=Path('weights.sha256').read_text(),
        root=str(R),python=sys.executable,python_version=sys.version,models=str(R.parent/'models'),adapter='canary/tools/vllm_duo',
        command='bash run_all.sh --resume',gpu=GPU,CPU=out('lscpu'),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text(),disk=out('df','-h','.'),
        hardware=out('nvidia-smi','--query-gpu=uuid,pci.bus_id,name,driver_version,power.limit,memory.total','--format=csv'),
        versions={p:importlib.metadata.version(p) for p in ['torch','vllm','triton','transformers','numpy']},
        env={k:v for k,v in os.environ.items() if k in 'PATH PYTHONPATH CUDA_VISIBLE_DEVICES OMP_NUM_THREADS MKL_NUM_THREADS HF_HUB_OFFLINE VLLM_ENABLE_V1_MULTIPROCESSING VLLM_ATTENTION_BACKEND'.split()},
        data='formal = 256 phase2 sample in original order. dev = deterministic 256 from remaining server MMLU-Pro test pool after normalized stem and ID exclusion. validation.parquet below 128. warm uses dev only.',
        sampling={'temperature':0,'top_p':1,'top_k':-1,'seed':42,'repetition_penalty':1.15,'include_prompt':False,'thinking':True,'context':8192,'fixed_ignore_eos':True,'calibration':False},
        original='phase2 had B512, F1024 and V4 grace. U maps to eligible B256 G512 F1024 W1 under v1.4 native three margin. No old runtime imports. 64 GiB passed preflight.',
        preflight='smoke4.log, smokeD2.log, tests2.log and switches.log. Missing historical M6 fixtures in v1.4, see tests.log.')
    freeze('manifest.json',inventory)
if __name__=='__main__':main()

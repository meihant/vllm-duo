import os,sys,json,hashlib,subprocess,time,statistics,math,signal,fcntl,shutil,gzip,csv
from pathlib import Path
R=Path(__file__).resolve().parent
os.chdir(R)
med=statistics.median
GPU=os.environ.get('GPU','')
def hashfile(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def write(p,t):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp'+str(os.getpid()))
    tmp.write_text(t);tmp.replace(p)
def dump(p,x):write(p,json.dumps(x,indent=2,ensure_ascii=False,default=str))
def out(*args):return subprocess.check_output(args,text=True).strip()
def verify(p):
    assert hashfile(p)==Path(p+'.sha256').read_text().split()[0],p+' checksum mismatch'
    return load(p)
def freeze(p,x):
    if Path(p).exists():
        if verify(p)!=x:raise RuntimeError(p+' conflicts with current inputs or selection')
    else:
        dump(p,x);write(p+'.sha256',hashfile(p)+'  '+p+'\n')
def manifests():
    files=sorted([p for k in ['base','exp','canary','splits'] for p in Path(k).rglob('*') if p.is_file() and '__pycache__' not in str(p)]+list(Path('.').glob('*.py'))+list(Path('.').glob('*.sh'))+[Path('changes/duo.patch'),Path('weights.sha256')])
    return {str(p):hashfile(p) for p in files}
def info():
    ver=verify('manifest.json')
    assert ver['files']==manifests(),'code or inputs changed'
    return ver
def hw():
    dev=out('nvidia-smi','--query-gpu=uuid,name,memory.used,driver_version,power.limit','--format=csv,noheader,nounits').split(', ')
    assert dev[0]==GPU and 'RTX PRO 6000 Blackwell' in dev[1],dev
    if int(dev[2])>128 or out('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'):raise RuntimeError('GPU busy '+str(dev))
    if shutil.disk_usage('.').free<2<<30:raise RuntimeError('disk space low')
    return dev
def identity(pid):return Path(f'/proc/{pid}/stat').read_text().split()[21]
def lock():
    f=open('/tmp/duo-'+GPU+'.lock','w')
    fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
    return f
def done_ok(p,key=None):
    try:
        d=load(p/'DONE')
        return (key is None or d['key']==key) and all(hashfile(p/k)==v for k,v in d['files'].items()) and (p/'exitcode').read_text()=='0'
    except (OSError,KeyError,ValueError):return False
def record(p):
    return dict(stage=p.parts[-4],group=p.parts[-3],rep=p.parts[-2],path=str(p.relative_to(R)),config=load(p/'config.json'),result=load(p/'result.json'))

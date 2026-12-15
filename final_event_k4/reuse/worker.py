"""Common model loader for isolated jobs. Nothing below changes the published study."""
import os, sys, time
from pathlib import Path

K=Path('final_event_k4')
A=K/'reuse'
C=K/'cache/reuse'
D=K/'coupling'
sys.path.insert(0,str(D.resolve()))

def check_guard():
    assert os.sched_getaffinity(0)<=set(range(4)) and __debug__
    fd=int(os.environ['REUSE_GUARD'])
    assert Path('/proc/self/fd',str(fd)).resolve()==(K/'tmp/panel-gpu.lock').resolve()
    assert os.environ['CUDA_VISIBLE_DEVICES'].isdigit()
    assert os.environ['OMP_NUM_THREADS']==os.environ['OPENBLAS_NUM_THREADS']=='1'


def load_model(model):
    check_guard()
    import torch, transformers
    from train import configure, load_model as backbone, read
    configure()
    assert torch.cuda.device_count()==1
    prop=torch.cuda.get_device_properties(0)
    if hasattr(prop,'uuid'):
        assert os.environ['REUSE_GPU_UUID'].lower().removeprefix('gpu-')==str(prop.uuid).lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(int(os.environ['REUSE_POOL_MIB'])*2**20/prop.total_memory,0)
    print(model,torch.__version__,transformers.__version__,prop.name, flush=True)
    x,meta,_=backbone(model)
    if model=='qwen':
        x.m.cache_dir=None
    assert not any(p.requires_grad for p in x.m.lm.parameters())
    rev=meta.get('model_revision',meta.get('revision'))
    assert rev==read(D/'fit_design.json')['revisions'][model]
    print('loaded',model,rev,x.m.embed.embedding_dim,flush=True)
    return x

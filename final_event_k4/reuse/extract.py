"""Cache projected acoustic evidence for the fixed writer training split and the old development recordings."""
from worker import *
check_guard()
import torch
from train import run
from sources import sha,save,read

@torch.no_grad()
def main(model,partition,x):
    t=time.monotonic()
    root=C/'features'/model/partition
    root.mkdir(parents=True,exist_ok=True)
    if partition=='train':
        clips=read(D/'training.json')
        lookup=read(K/'waveform_sha256.json')['esc']
        items=[(str(i),c['path'],lookup[c['path']]) for i,c in enumerate(clips)]
    elif partition=='dev':
        groups=read(D/'mixtures.json')['FSD']
        items=[(str(i*4+j),c['path'],c['wave']) for i,g in enumerate(groups[:32])
               for j,c in enumerate(g['clips'][::2]) if c['timing']=='seq']
        assert len(items)==128
    else:
        raise ValueError(partition)
    records={}
    for i,(name,path,h) in enumerate(items):
        assert sha(Path(path))==h
        dest=root/(name+'.pt')
        if not dest.exists():
            a=x.audio(path).contiguous().cpu().clone()
            assert torch.isfinite(a).all() and a.ndim==2 and a.dtype==torch.bfloat16
            run.save(a,dest)
        z=torch.load(dest,weights_only=True,map_location='cpu')
        assert z.size(1)==x.m.embed.embedding_dim and z.dtype==torch.bfloat16 and torch.isfinite(z).all()
        records[name]=dict(path=path,wave=h,frames=len(z),sha256=sha(dest))
        if i==0 or (i+1)%32==0:
            print(model,partition,i+1,tuple(z.shape),time.monotonic()-t,flush=True)
        x.audio.cache_clear()
    save(root/'complete.json',dict(model=model,partition=partition,records=records,
        seconds=time.monotonic()-t,peak_mib=torch.cuda.max_memory_allocated()//2**20))

if __name__=='__main__':
    model=load_model(sys.argv[1])
    for part in sys.argv[2:]:
        main(sys.argv[1],part,model)

"""Old development clips, four actual KV positions and complete byte accounting."""
from worker import A,C,D,check_guard,load_model
check_guard()
import torch,numpy as np
import sys,os,time
from reader import checkpoints
from train import run,save_gz
from sources import sha,read,save
from pairing import SEEDS
from slot_transform import readback
from slot_codec import read_bank
from slots import shared_prefix


@torch.no_grad()
def main(m,method):
    start=time.perf_counter()
    dir=C/'short'/m/method
    out=A/m/'short'/method
    meta=read(out/'basis.json')
    x=load_model(m)
    param=checkpoints(m,SEEDS,device=x.device)
    prefix=shared_prefix(x)
    packets={}
    for bits in (4,8):
        src=dir/f'dev{bits}.npy'
        assert sha(src)==meta[str(bits)]['sha']
        packets[bits]=np.load(src,allow_pickle=False)
        assert packets[bits].dtype==np.uint8 and packets[bits].shape==(128,x.m.embed.embedding_dim*8)
    assert sha(dir/'basis.npz')==meta['basis']
    bank=read_bank(dir/'basis.npz',x.device)
    assert sha(out/'dev.json')==meta['dev']
    raw=read(out/'dev.json')
    x.audio=x.prefix=lambda *a:(_ for _ in ()).throw(AssertionError())
    files={}
    for i,g in enumerate(read(D/'mixtures.json')['FSD'][:32]):
        group=[]
        for j,c in enumerate(g['clips'][::2]):
            idx=4*i+j
            assert c['path']==raw['features'][str(idx)]['path']
            result={}
            for bits in (4,8):
                record=torch.from_numpy(packets[bits][idx]).to(x.device)
                result[str(bits)]=readback(x,prefix,record,c['stems'],param,method,bank,bits)
            group.append(result)
        dest=out/f'{i:02}.json.gz'
        save_gz(dict(model=m,method=method,group=i,clips=group,seeds=list(SEEDS)),dest)
        files[dest.name]=sha(dest)
        if not i or (i+1)%8==0:print(m,method,'groups',i+1,'time',round(time.perf_counter()-start,1),flush=True)
    save(out/'complete.json',dict(files=files,model=m,method=method,parameters=sha(out/'basis.json'),
                  seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20))
if __name__=='__main__':main(*sys.argv[1:])

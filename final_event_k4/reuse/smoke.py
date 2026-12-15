"""End-to-end compatibility check, using the previous study only."""
from worker import *
check_guard()
from score import old,writing,reading,read,sha,checkpoints,SEEDS,state,torch,MODES

@torch.no_grad()
def smoke(model):
    clips=[read(D/'mixtures.json')['FSD'][0]['clips'][0],
           read(D/'domestic_sources.json')['groups'][0][0]]
    clips[1]['wave']=sha(Path(clips[1]['path']))
    x=load_model(model)
    weights={m:checkpoints(model,SEEDS,arm=m,device=x.device) for m in ('matched','balanced','blind')}
    weights['original'],weights['axes']=old(model,x.device)
    banks={'frame':state(model,x.device),'legacy':state(model,x.device,True)}
    for c in clips:
        begin=time.monotonic()
        raw,enc=writing(x,c,weights,banks)
        time1=time.monotonic()
        assert all(raw[k].nbytes==8*x.m.embed.embedding_dim for k in MODES)
        z={k:torch.from_numpy(v).to(x.device) for k,v in raw.items()}
        dec=reading(x,z,c['stems'],weights['matched'],banks,True)
        print(model,len(c['stems']),'frames',enc['frames'],'writing',round(time1-begin,3),
              'reading',round(time.monotonic()-time1,3),
              'Mib',torch.cuda.max_memory_allocated()//2**20,flush=True)
        print('encode keys',list(enc),'decode keys',list(dec))
    print('Smoke OK',flush=True)
if __name__=='__main__':smoke(sys.argv[1])

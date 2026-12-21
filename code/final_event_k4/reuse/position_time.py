"""Independent synchronized measurements on old recordings. Never selects a rule."""
from worker import A,C,D,check_guard,load_model
check_guard()
import hashlib,random,sys,time
import numpy as np
import torch
import torch.nn.functional as F
from train import run
from design import sha,read,save
from position_design import tests,stamp
from reader import checkpoints
from position_decoder import unpack_coefficients,summarize,direct_read,rewrite
from position_score import clips
from memory import unpack
from acoustic import state
from score import forbidden

RNG=2026121461
WARMUP=4


@torch.no_grad()
def main(m):
    cfg=read(A/'position_plan.json')['models'][m]
    sig=stamp()
    x=load_model(m)
    x.audio=x.prefix=forbidden
    weights=checkpoints(m,[17],device=x.device)
    bank=state(m,x.device)
    rng=random.Random(RNG)
    all_rows=[]
    arms=['full',*tests(m)]
    def one(r,name,question,text):
        z=torch.from_numpy(r).to(x.device)
        if name=='full':
            frames=unpack(z,bank)
            e=list(range(len(frames)+1))
            timed=False
        else:
            coef=unpack_coefficients(z,bank)
            _,frames,e,timed=next(summarize(coef,bank,[name]))
        if cfg['policy']=='direct':
            return direct_read(x,frames,[x.template(text)[1]],e,timed)[0]
        a=rewrite(x,frames,[question],weights,e,timed)
        return x.read([a[0,0]],[text])[0]
    for k,group,packets in clips(m,'dev',bank,x.device):
        for j,(c,r) in enumerate(zip(group,packets,strict=True)):
            i=4*int(k)+j
            q=c['stems'][(i%4)^2]
            order=(i//4)%2
            text=q+run.SUFFIX[order]
            for s in (None,q,text):x.template(s)
            if i<WARMUP:
                for name in arms:one(r,name,q,text)
            schedule=arms.copy()
            rng.shuffle(schedule)
            times={}
            scores={}
            for name in schedule:
                torch.cuda.synchronize()
                t=time.perf_counter_ns()
                v=one(r,name,q,text)
                torch.cuda.synchronize()
                times[name]=(time.perf_counter_ns()-t)*1.e-6
                assert v.shape==(2,) and v.isfinite().all()
                scores[name]=v.float().tolist()
            all_rows.append(dict(index=i,group=k,wave=c['wave'],packet=hashlib.sha256(r.tobytes()).hexdigest(),
                 layout=order,question=q,ms=times,scores=scores,order=schedule))
        if len(all_rows)%32==0:print(m,len(all_rows),'timed records',flush=True)
    assert len(all_rows)==128
    save(A/m/'position_timing.json',dict(plan=sig,choice=sha(A/'position_lock.json'),
            method=cfg['policy'],names=arms,model=m,seed=17,rng=RNG,warmup=WARMUP,measurements=all_rows,
            torch=str(torch.__version__),hardware=torch.cuda.get_device_name(),peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':main(sys.argv[1])

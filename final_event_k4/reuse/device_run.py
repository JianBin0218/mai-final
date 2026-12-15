"""One-process numerical recheck of the two primary MiDashengLM endpoints."""
from worker import A,C,check_guard,load_model
check_guard()
import sys
import time
import os
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from acoustic import state
from train import save_gz,run
from reader import checkpoints,prefix,write_states,all_pairs,direct
from design import SEEDS,groups,read,save,sha
from device_report import setup
from memory import write_record,unpack
from score import forbidden,to_lists


@torch.no_grad()
def main(m):
    assert m=='dasheng'
    entry=setup()
    x=load_model(m)
    w=checkpoints(m,SEEDS,device=x.device)
    basis=state(m,x.device)
    audio=x.audio
    x.audio=x.prefix=forbidden
    folder=A/m/'one_device'
    folder.mkdir(exist_ok=True)
    original=read(A/m/'encode/complete.json')
    meta=dict(id=os.environ['REUSE_GPU_UUID'],torch=str(torch.__version__),
              gpu=os.environ['CUDA_VISIBLE_DEVICES'],name=torch.cuda.get_device_name())
    job=dict(study=entry,model=m,previous=sha(A/m/'encode/complete.json'))
    files={}
    started=time.monotonic()
    for key,clips in groups():
        if not key.startswith('familiar-'):continue
        f=folder/(key+'.json.gz')
        pairs=clips[::2]
        if not f.exists():
            bank=C/'records'/m/(key+'.npz')
            assert sha(bank)==original['records'][bank.name]
            with np.load(bank,allow_pickle=False) as z:
                stored=torch.from_numpy(z['q4'][::2].copy()).to(x.device)
            data=[]
            for c,v in zip(pairs,stored,strict=True):
                assert sha(Path(c['path']))==c['wave']
                a=audio(c['path'])
                sig=run.tensor_id(a)
                fresh=write_record(a,basis)
                stems=c['stems']
                latents=write_states(x,prefix(x,a),stems,w)
                old=all_pairs(x,latents,stems)
                del latents,a
                audio.cache_clear()
                z=direct(x,unpack(fresh,basis),stems)
                y=direct(x,unpack(v,basis),stems)
                outputs=to_lists(dict(matched=old,fresh=z,stored=y))
                data.append(dict(source=c['wave'],audio_id=sig,answers=outputs,original=run.tensor_id(v),
                                 fresh=run.tensor_id(fresh),changed=int((v!=fresh).sum())))
            save_gz(dict(job=job,hardware=meta,key=key,clips=data),f)
        r=json.loads(gzip.decompress(f.read_bytes()))
        assert r['job']==job and r['key']==key and r['hardware']==meta
        assert [v['source'] for v in r['clips']]==[c['wave'] for c in pairs]
        files[f.name]=sha(f)
        if len(files)==1 or len(files)%10==0:
            print(m,'paired repeat',len(files),round(time.monotonic()-started,2),flush=True)
    assert len(files)==80 and entry==setup()
    save(folder/'complete.json',dict(job=job,hardware=meta,files=files,seconds=time.monotonic()-started))


if __name__=='__main__':main(sys.argv[1])

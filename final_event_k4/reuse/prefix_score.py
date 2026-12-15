"""Read physical prefixes or decode a budget-matched waveform, in separate jobs."""
from worker import check_guard,load_model
check_guard()
import os
import sys
import time
import json
import gzip
import torch
from design import save,sha,read,SEEDS
from sources import digest
from prefix_new import root,manifest,groups,run_spec,STAGES,PARTS
from reader import ask,direct,checkpoints
from score import forbidden,to_lists
from train import save_gz
import progressive as pc
import packet_opus
from adaptive import coordinates
from prefix_new import path as source


@torch.no_grad()
def main(m,stage):
    spec=run_spec(m,stage)
    raw=read(manifest(m))['groups']
    folder=root(m,stage)
    folder.mkdir(exist_ok=True,parents=True)
    x=load_model(m)
    encoder=x.audio if stage=='wave' else None
    x.audio=x.prefix=forbidden
    params=checkpoints(m,SEEDS,device=x.device) if m=='qwen' else None
    space=coordinates(x) if stage=='prefix' else None
    start=time.monotonic()
    hardware=dict(device=torch.cuda.get_device_name(),uuid=os.environ['REUSE_GPU_UUID'],torch=torch.__version__)
    files={}
    for key,g in groups():
        f=folder/(key+'.json.gz')
        if not f.exists():
            rows=[]
            for i,c in enumerate(g):
                inp=raw[key][i]
                scores={}
                signatures={}
                assert inp['wave']==c['wave']
                for name in STAGES[stage]:
                    expected=inp['items'][name]
                    b=source(m,name,key,i).read_bytes()
                    signatures[name]=digest(b)
                    assert signatures[name]==expected['sha'] and len(b)==spec['size']==expected['bytes']
                    if stage=='wave':
                        stream,checksum=packet_opus.decoded(b)
                        assert checksum==expected['pcm']
                        encoder.cache_clear()
                        z=encoder(stream)
                        stream.close()
                        encoder.cache_clear()
                    else:
                        z=torch.from_numpy(pc.decode(b,space)).to(x.device,dtype=x.dtype)
                    assert z.shape==((256,4096) if m=='qwen' else (51,3584)) and z.isfinite().all()
                    scores[name]=ask(x,z,c['stems'],params) if params else direct(x,z,c['stems'])[None]
                rows.append(dict(wave=c['wave'],signatures=signatures,answers=to_lists(scores)))
            save_gz(dict(job=spec,key=key,clips=rows,hardware=hardware),f)
        item=json.loads(gzip.decompress(f.read_bytes()))
        assert item['job']==spec and item['key']==key
        assert [r['wave'] for r in item['clips']]==[c['wave'] for c in g]
        files[f.name]=sha(f)
        if len(files)%16==0:print(m,stage,len(files),round(time.monotonic()-start,2))
    assert len(files)==sum(PARTS.values()) and spec==run_spec(m,stage)
    save(folder/'complete.json',dict(job=spec,files=files,hardware=hardware,
        seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':main(*sys.argv[1:])

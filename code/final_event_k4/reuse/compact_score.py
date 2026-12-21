"""Read a deterministic Opus packet sequence with no access to the original audio."""
import sys,time,json,gzip
from worker import A,check_guard,load_model
check_guard()
import torch
from design import read,save,sha,SEEDS,groups
from compact_design import stamp,DIVISORS
from packet_opus import decoded,path as stream_path
from reader import ask,checkpoints,direct
from train import run,save_gz
from score import to_lists


@torch.no_grad()
def main(m):
    tag=stamp()
    manifests=read(A/'compact.json')['groups']
    folder=A/m/'control_compact'
    folder.mkdir(exist_ok=True)
    start=time.monotonic()
    x=load_model(m)
    weights=checkpoints(m,SEEDS,device=x.device)
    files={}
    job=dict(model=m,stamp=tag)
    for key,clips in groups():
        if key not in manifests:continue
        target=folder/(key+'.json.gz')
        if not target.exists():
            rows=[]
            for j,c in enumerate(clips[::2]):
                assert c['timing']=='seq'
                answers={}
                for d in DIVISORS:
                    pin=manifests[key][j][m][str(d)]
                    f=stream_path(m,key,j,d)
                    assert pin['source']==c['wave'] and sha(f)==pin['packet']
                    tmp,h=decoded(f.read_bytes())
                    assert h==pin['pcm']
                    x.audio.cache_clear()
                    seq=x.audio(tmp)
                    x.audio.cache_clear()
                    tmp.close()
                    assert torch.isfinite(seq).all() and seq.dtype==torch.bfloat16
                    v=dict(direct=direct(x,seq,c['stems']),rebind=ask(x,seq,c['stems'],weights))
                    answers[str(d)]=dict(packet=pin['packet'],frames=len(seq),
                            acoustic=run.tensor_id(seq),**to_lists(v))
                rows.append(dict(source=c['wave'],answers=answers))
            save_gz(dict(job=job,key=key,clips=rows),target)
        row=json.loads(gzip.decompress(target.read_bytes()))
        assert row['job']==job and row['key']==key and [v['source'] for v in row['clips']]==[c['wave'] for c in clips[::2]]
        files[target.name]=sha(target)
        if len(files)==1 or len(files)%10==0:
            print(m,'compact',len(files),'seconds',round(time.monotonic()-start,2),flush=True)
    assert len(files)==80 and tag==stamp()
    save(folder/'complete.json',dict(job=job,files=files,device=torch.cuda.get_device_name(),
             seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20,
             torch=str(torch.__version__)))


if __name__=='__main__':main(sys.argv[1])

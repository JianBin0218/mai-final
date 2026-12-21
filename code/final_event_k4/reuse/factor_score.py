"""Measure reads on old sources or locked sequential cohorts. Full archives are immutable."""
from worker import A,C,D,check_guard,load_model
check_guard()
import os,gzip,json,time,hashlib,sys
import numpy as np
import torch
from design import read,save,sha,SEEDS,groups
from factor_design import profile,requests,stamp
from factor import convert,decoder_inputs
from memory import write_record
from rates import shrink,unpack as small
from acoustic import state
from reader import ask,direct,checkpoints
from score import forbidden
from train import save_gz


def inputs(m,bank,dev):
    if dev:
        root=C/'features'/m/'dev'
        meta=read(root/'complete.json')['records']
        for i,g in enumerate(read(D/'mixtures.json')['FSD'][:32]):
            raw=[]
            for j,c in enumerate(g['clips'][::2]):
                idx=str(i*4+j)
                path=root/(idx+'.pt')
                assert sha(path)==meta[idx]['sha256'] and c['wave']==meta[idx]['wave']
                a=torch.load(path,map_location=bank['basis'].device,weights_only=True)
                raw.append(write_record(a,bank).cpu().numpy())
            yield f'{i:02d}',g['clips'][::2],np.stack(raw),'dev'
    else:
        frozen=read(A/m/'encode/complete.json')['records']
        for key,clips in groups():
            kind=clips[0]['tag']
            if kind=='home':continue
            p=C/'records'/m/(key+'.npz')
            assert frozen[p.name]==sha(p)
            with np.load(p,allow_pickle=False) as z:raw=z['q4'][::2].copy()
            yield key,clips[::2],raw,kind


def recode(b,rms,d,names):
    alt=[name for name in names if not name.startswith('frame')]
    codes=convert(b.tobytes(),rms,d,alt)
    for k in set(names)-set(alt):
        codes[k]=shrink(b,d,int(k.split('_')[1])).tobytes()
    assert set(codes)==set(names)
    return {k:np.frombuffer(v,dtype=np.uint8) for k,v in codes.items()}


def digest(buf):
    return hashlib.sha256(buf.tobytes()).hexdigest()


@torch.no_grad()
def main(m,mode):
    assert mode in ('dev','test')
    dev=mode=='dev'
    tag=stamp()
    start=time.monotonic()
    rule=profile(m)['rule']
    src=(C/'features'/m/'dev' if dev else A/m/'encode')/'complete.json'
    job=dict(stamp=tag,model=m,stage=mode,source=sha(src),choice=None if dev else sha(A/'factor_lock.json'),rule=rule,
             requests={k:requests(m,k) for k in (['dev'] if dev else ['familiar','unseen'])})
    folder=A/m/('factor_'+mode)
    cache=C/'factor'/m/mode
    for p in (folder,cache):p.mkdir(exist_ok=True,parents=True)
    x=load_model(m)
    x.audio=x.prefix=forbidden
    bank=state(m,x.device)
    w=checkpoints(m,SEEDS,device=x.device) if rule=='rebind' else None
    rms=bank['rms'].cpu().numpy()
    d=len(bank['center'])
    files={}
    packets={}
    for key,clips,bases,part in inputs(m,bank,dev):
        names=job['requests'][part]
        path=folder/(key+'.json.gz')
        pack=cache/(key+'.npz')
        if not pack.exists():
            arrays=[recode(b,rms,d,names) for b in bases]
            values={k:np.stack([q[k] for q in arrays]) for k in names}
            if dev:values['full']=bases
            with pack.with_suffix('.part').open('wb') as fh:np.savez(fh,**values)
            pack.with_suffix('.part').replace(pack)
        packets[key]=sha(pack)
        if not path.exists():
            with np.load(pack,allow_pickle=False) as z:
                if dev:assert np.array_equal(z['full'],bases)
                fileset={k:z[k] for k in names}
            answers=[]
            for j,c in enumerate(clips):
                assert c['timing']=='seq'
                results={}
                for k in names:
                    blob=fileset[k][j]
                    assert len(blob)==8*d//int(k.split('_')[1])
                    if k.startswith('frame_'):
                        a=small(torch.from_numpy(blob).to(x.device),bank,int(k.split('_')[1]))
                    else:
                        a=decoder_inputs(blob.tobytes(),rms,bank)
                    assert a.isfinite().all() and len(a)==int.from_bytes(bases[j,-2:].tobytes(),'little')
                    y=ask(x,a,c['stems'],w) if rule=='rebind' else direct(x,a,c['stems'])[None]
                    assert y.isfinite().all() and y.shape==(6 if w else 1,4,2,2)
                    results[k]=dict(logits=y.tolist(),bytes=len(blob),packet=digest(blob))
                answers.append(dict(source=c['wave'],original=digest(bases[j]),answers=results))
            save_gz(dict(job=job,key=key,part=part,clips=answers,archive=packets[key]),path)
        row=json.loads(gzip.decompress(path.read_bytes()))
        assert row['job']==job and row['key']==key and row['archive']==packets[key]
        assert [r['source'] for r in row['clips']]==[c['wave'] for c in clips]
        files[path.name]=sha(path)
        if len(files)==1 or len(files)%8==0:
            print(m,mode,key,len(files),'elapsed',round(time.monotonic()-start,2),flush=True)
    assert len(files)==(32 if dev else 144) and stamp()==tag
    save(folder/'complete.json',dict(job=job,files=files,records=packets,device=torch.cuda.get_device_name(),
         seconds=time.monotonic()-start))
if __name__=='__main__':main(*sys.argv[1:])

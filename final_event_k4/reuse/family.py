"""Generalization check with the previously archived model-panel writers."""
from worker import K,A,C,D,check_guard
check_guard()
from family_design import P,ORIGINAL,FAMILIES,parts,packet,stamp,basis,read,save,sha
from acoustic import state
from memory import write_record,unpack
from pathlib import Path
from functools import lru_cache
import io,base64,os,sys,time,gzip,json
import soundfile as sf
import numpy as np
import pandas  # Initialize before run adds the historical bottleneck.py to sys.path.
import torch,transformers
sys.path.insert(0,str(P.resolve()))
from transfer_panel import Writer,run


def load(m):
    assert torch.cuda.device_count()==1
    torch.manual_seed(17)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prop=torch.cuda.get_device_properties(0)
    if hasattr(prop,'uuid'):
        assert os.environ['REUSE_GPU_UUID'].lower().removeprefix('gpu-')==str(prop.uuid).lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(int(os.environ['REUSE_POOL_MIB'])*2**20/prop.total_memory,0)
    x=Writer(m)
    assert not any(p.requires_grad for p in x.m.lm.parameters())
    assert x.m.embed.embedding_dim==read(A/'family_lock.json')['models'][m]['width']
    weights=[torch.load(P/m/str(s)/'question.pt',map_location=x.device,weights_only=True) for s in ORIGINAL]
    x.w.load_state_dict(weights[0])
    x.w.requires_grad_(False)
    print(m,prop.name,torch.__version__,transformers.__version__,x.m.embed.embedding_dim,flush=True)
    return x,weights


def generic_template(x,verify):
    if x.name!='voxtral':return
    buf=io.BytesIO()
    sf.write(buf,np.zeros(16000,np.float32),16000,format='WAV')
    placeholder=base64.b64encode(buf.getvalue()).decode('ascii')
    @lru_cache(None)
    def template(text):
        inputs=[dict(type='audio',base64=placeholder),dict(type='text',text=text or '')]
        ids=x.proc.apply_chat_template([dict(role='user',content=inputs)]).input_ids[0].to(x.device)
        positions=(ids==x.base.config.audio_token_id).nonzero().flatten()
        assert int(positions[-1]-positions[0])+1==len(positions)
        prefix=x.m.embed(ids[:positions[0]])
        suffix=x.m.embed(ids[positions[-1]+1:])
        return prefix.detach(),suffix.detach()
    if verify:
        qs=read(D/'training.json')[0]['questions']
        for text in [q['stem']+suf for q in qs for suf in ('',run.SUFFIX[0],run.SUFFIX[1])]:
            for a,b in zip(x.template(text),template(text)):assert torch.equal(a,b)
    x.template=template


def write(x,a,qs,weights):
    # Some native templates place the question before the sound. Run the full
    # native sequence in all cases. Only each sample's own text is visible.
    base=x.sequences([a]*len(qs),qs)
    values=[]
    for w in weights:
        seq=[torch.cat((r,w['tokens'].to(x.dtype))) for r in base]
        hidden=x.hidden(seq)
        z=torch.stack([hidden[i,len(s)-4:len(s)].float() for i,s in enumerate(seq)])
        values.append(z*w['scale']+w['bias'])
    return torch.stack(values)


def training(x,m,weights,tag):
    root=C/'features'/m/'train'
    root.mkdir(exist_ok=True,parents=True)
    hashes=read(K/'waveform_sha256.json')['esc']
    clips=read(D/'training.json')
    assert len(clips)==192 and read(K/'clips.json')['train']==clips
    check=x.verify_native(clips[0])
    q=[v['stem'] for v in clips[0]['questions']]
    z=write(x,x.audio(clips[0]['path']),q,weights[:1])[0]
    assert torch.equal(z,x.write(clips[0]['path'],q))
    check['exact_writer']=True
    print(m,check,flush=True)
    meta={}
    for i,c in enumerate(clips):
        p=c['path']
        f=root/f'{i}.pt'
        assert sha(Path(p))==hashes[p]
        if not f.exists():
            feats=x.audio(p).cpu().contiguous().clone()
            assert len(feats)>=32 and feats.dtype==torch.bfloat16 and torch.isfinite(feats).all()
            run.save(feats,f)
        v=torch.load(f,map_location='cpu',weights_only=True)
        assert v.ndim==2 and v.shape[1]==x.m.embed.embedding_dim and v.dtype==torch.bfloat16
        meta[str(i)]=dict(path=p,sha256=sha(f),wave=hashes[p],frames=len(v))
        x.audio.cache_clear()
        if (i+1)%48==0:print(m,len(meta),'frames',len(v),flush=True)
    result=dict(model=m,stamp=tag,records=meta,compatibility=check,
                  torch=torch.__version__,transformers=transformers.__version__)
    save(root/'complete.json',result)
    (A/m).mkdir(parents=True,exist_ok=True)
    save(A/m/'training_features.json',result)


def present(x,a,qs,weights):
    z=write(x,a,qs,weights)
    texts=[q+run.SUFFIX[l] for q in qs for l in (0,1)]
    vals=[row for seed in z for row in seed for _ in texts]
    prompts=texts*(len(qs)*len(weights))
    cross=torch.cat([x.read(vals[j:j+24],prompts[j:j+24]) for j in range(0,len(vals),24)])
    cross=cross.view(len(weights),4,4,2,2)
    direct=torch.cat([x.read([a]*4,texts[i:i+4]) for i in (0,4)]).view(4,2,2)
    assert torch.isfinite(cross).all() and torch.isfinite(direct).all()
    return dict(cross=cross.tolist(),direct=direct.tolist(),frames=len(a),audio_id=run.tensor_id(a))


def forbidden(*args,**kwargs):
    raise RuntimeError('Audio encoder cannot run during readout')


def encode(x,m,clips,weights,bank,file):
    items=[]
    packets=[]
    for c in clips:
        assert sha(Path(c['path']))==c['wave']
        a=x.audio(c['path'])
        assert a.dtype==torch.bfloat16 and torch.isfinite(a).all()
        packets.append(write_record(a,bank).cpu().numpy())
        items.append(dict(wave=c['wave'],**present(x,a,c['stems'],weights)))
        x.audio.cache_clear()
    with file.with_suffix('.part').open('wb') as f:np.savez(f,code=np.stack(packets))
    file.with_suffix('.part').replace(file)
    return items


def decode(x,m,clips,weights,bank,file,expected):
    assert sha(file)==expected
    with np.load(file,allow_pickle=False) as f:
        arr=f['code']
    assert arr.shape==(4,8*x.m.embed.embedding_dim) and arr.dtype==np.uint8
    return [present(x,unpack(torch.from_numpy(v).to(x.device),bank),c['stems'],weights) for v,c in zip(arr,clips)]


@torch.no_grad()
def main(m,stage):
    assert m in FAMILIES and stage in ('train','encode','decode')
    tag=stamp()
    start=time.perf_counter()
    x,weights=load(m)
    generic_template(x,stage=='train')
    if stage=='train':
        training(x,m,weights,tag)
        assert stamp()==tag
        return
    root=A/m/stage
    root.mkdir(exist_ok=True)
    packet(m,'any').parent.mkdir(parents=True,exist_ok=True)
    pin=basis(m)
    bank=state(m,x.device)
    if stage=='decode':
        x.audio=forbidden
        data=read(A/m/'encode/complete.json')
        assert data['stamp']==tag and data['basis']==pin
    files={}
    blocks={}
    for j,(key,clips) in enumerate(parts()):
        file=packet(m,key)
        f=root/(key+'.json.gz')
        if not f.exists():
            if stage=='encode':
                results=encode(x,m,clips,weights,bank,file)
            else:
                results=decode(x,m,clips,weights,bank,file,data['packets'][key])
            row=dict(key=key,model=m,stage=stage,stamp=tag,basis=pin,packet=sha(file),clips=results)
            part=f.with_suffix('.part')
            part.write_bytes(gzip.compress(json.dumps(row,allow_nan=False,separators=(',',':')).encode(),mtime=0))
            part.replace(f)
        info=json.loads(gzip.decompress(f.read_bytes()))
        assert (info['key'],info['model'],info['stage'],info['stamp'])==(key,m,stage,tag)
        assert info['packet']==sha(file) and info['basis']==pin
        files[f.name]=sha(f)
        blocks[key]=info['packet']
        if not j or (j+1)%12==0:print(m,stage,j+1,'in',round(time.perf_counter()-start,1),flush=True)
    assert len(files)==144 and stamp()==tag and pin==basis(m)
    save(root/'complete.json',dict(stamp=tag,model=m,stage=stage,files=files,packets=blocks,basis=basis(m),
        seconds=time.perf_counter()-start,torch=torch.__version__,transformers=transformers.__version__,
        peak_mib=torch.cuda.max_memory_allocated()//2**20,device=torch.cuda.get_device_name()))
if __name__=='__main__':main(*sys.argv[1:])

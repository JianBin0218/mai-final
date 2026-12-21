"""Development pilot restricted to 16 previously tested sequential quartets."""
from worker import A,C,check_guard,load_model
check_guard()
import gzip
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from acoustic import state
from memory import write_record, unpack
from reader import checkpoints, prefix, write_states, all_pairs, ask, direct
from design import SEEDS, save, sha
from train import run, save_gz
from score import forbidden, to_lists, packets_to_disk
from adaptive_report import setup, cases, CODES
import adaptive as ad
import packet_opus


def apply(x,m,seq,stems,w):
    if m=='qwen':
        return ask(x,seq,stems,w)
    return direct(x,seq,stems)[None]


def feature(x,raw,space):
    return torch.from_numpy(ad.decode(raw,space)).to(device=x.device,dtype=x.dtype)


@torch.no_grad()
def main(m):
    root = A/m/'adaptive_dev'
    cache = C/'adaptive_dev'/m
    job = setup(m)
    root.mkdir(exist_ok=True)
    cache.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    x = load_model(m)
    audio = x.audio
    x.prefix = x.audio = forbidden
    space = ad.coordinates(x)
    bank = state(m,x.device)
    params = checkpoints(m,SEEDS,device=x.device)
    meta = dict(id=os.environ['REUSE_GPU_UUID'],torch=str(torch.__version__),name=torch.cuda.get_device_name())
    files = {}
    for key,clips in cases():
        path = root/(key+'.json.gz')
        rawfile = cache/(key+'.npz')
        if not path.exists():
            rows, packets = [], []
            for c in clips:
                assert sha(Path(c['path']))==c['wave']
                a = audio(c['path'])
                audio.cache_clear()
                z = a.float().cpu().numpy()
                d = z.shape[1]
                # Construct every candidate before the question strings are read.
                frame = write_record(a,bank)
                raw = dict(frame=frame.cpu().numpy().tobytes(),
                    uniform=ad.encode(z,space,True),adaptive=ad.encode(z,space),
                    opus=packet_opus.pack(packet_opus.mono(c['path']),8*d))
                assert set(raw)==set(CODES) and all(len(v)==8*d for v in raw.values())
                packets.append({k:np.frombuffer(v,np.uint8) for k,v in raw.items()})
                stems = c['stems']
                u = write_states(x,prefix(x,a),stems,params)
                answers = dict(matched=all_pairs(x,u,stems))
                if m=='dasheng':
                    answers['full'] = direct(x,a,stems)[None]
                fresh = run.tensor_id(a)
                del u,a
                answers['frame'] = apply(x,m,unpack(frame,bank),stems,params)
                errors = {}
                for k in ('uniform','adaptive'):
                    y = feature(x,raw[k],space)
                    errors[k] = float(np.sum((y.float().cpu().numpy()-z)**2)/np.sum(z*z))
                    answers[k] = apply(x,m,y,stems,params)
                stream,h = packet_opus.decoded(raw['opus'])
                ac = audio(stream)
                audio.cache_clear()
                stream.close()
                answers['opus'] = apply(x,m,ac,stems,params)
                rows.append(dict(source=c['wave'],audio=fresh,pcm=h,answers=to_lists(answers),loss=errors))
            packets_to_disk(rawfile,packets)
            save_gz(dict(job=job,hardware=meta,key=key,clips=rows,packets=sha(rawfile)),path)
        r = json.loads(gzip.decompress(path.read_bytes()))
        assert r['job']==job and r['key']==key and r['packets']==sha(rawfile)
        assert [v['source'] for v in r['clips']]==[c['wave'] for c in clips]
        files[path.name] = sha(path)
        print(m,key,round(time.monotonic()-start,2),flush=True)
    assert len(files)==16 and setup(m)==job
    save(root/'complete.json',dict(job=job,files=files,seconds=time.monotonic()-start,hardware=meta))


if __name__=='__main__':
    main(*sys.argv[1:])

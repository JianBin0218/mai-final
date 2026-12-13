"""Matched packets, independent emitted histories. Only the router query is replaced."""
import os, sys, time, json, struct, hashlib
from pathlib import Path
from resolver import resolve
D=Path('final_event_k4/referent_route')
sys.path.insert(0,str((D.parent/'natural_dialog').resolve()))
import importlib.util
spec=importlib.util.spec_from_file_location('prior_reader',D.parent/'natural_dialog/score.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
from common import transcript, read, save, sha, SEEDS, ROOT, PREV
from routing import Router, unpack
from evaluate import old, save_rows
import torch

ARMS=('original','rewrite','listen')

def rollout(c,x,name,router,header,blob,i):
    rows=[]
    times=[]
    memo={}
    offline=None
    for seed in SEEDS:
        raw=bytes.fromhex(header[str(seed)])
        packet=raw+c['writer'].encode()+b'\0'+blob
        assert len(packet)<=24576
        m,source,_=unpack(packet)
        k=i%3
        order=ARMS[k:]+ARMS[:k]
        if i//3%2: order=order[::-1]
        for arm in order:
            feat=None
            hist=[(source,int(m>0))]
            for t,turn in enumerate(c['turns']):
                q=turn['yes'] if hist[-1][1] else turn['no']
                live=seed==17
                if live:
                    torch.cuda.synchronize()
                    start=time.perf_counter_ns()
                margin,source,audio=unpack(packet)
                inp,label,neg,rewritten=(resolve(hist,q) if arm=='rewrite' else (q,None,None,False))
                branch='audio' if arm=='listen' else router.decide(source,inp,margin,seed)[0]
                encoded=0
                if branch=='audio':
                    prompt=transcript(hist,q)
                    if live:
                        if feat is None:
                            feat=old.get_features(x,name,audio)
                            encoded=1
                        ans=prior.acoustic(x,feat,prompt)
                    elif prompt in memo:
                        ans=memo[prompt]
                    else:
                        if offline is None: offline=old.get_features(x,name,audio)
                        ans=prior.acoustic(x,offline,prompt)
                else: ans=int((margin>0)^(branch=='opposite'))
                if live:
                    torch.cuda.synchronize()
                    ms=(time.perf_counter_ns()-start)/1e6
                    times.append(dict(id=c['id'],group=c['group'],turn=t,context=int(turn['context']),arm=arm,ms=ms,encoded=encoded))
                if branch=='audio': assert memo.setdefault(prompt,ans)==ans
                gold=c['wlabel' if turn['role']=='old' else 'tlabel']
                rows.append(dict(id=c['id'],group=c['group'],story=c['story'],turn=t,seed=seed,context=int(turn['context']),role=turn['role'],arm=arm,previous=hist[-1][1],question=q,router_query=inp,branch=branch,answer=ans,truth=c[turn['role']]^turn['invert'],rewritten=int(rewritten),referent=label,target=gold,invert=turn['invert'],predicted_invert=neg))
                hist.append((q,ans))
    return dict(rows=rows,times=times)

@torch.inference_mode()
def main(name):
    old.configure()
    hashes=read(D/'frozen.json')
    assert all(sha(Path(p))==h for p,h in hashes.items())
    hashes[str(D/'streams.json')]=sha(D/'streams.json')
    stamp=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    clips=read(D/'manifest.json')
    streams=read(D/'streams.json')
    folder=D/name
    folder.mkdir(exist_ok=True)
    cache=ROOT/'cache/referent_route'/stamp/name
    cache.mkdir(parents=True,exist_ok=True)
    x=old.get_model(name)
    states=old.frozen(name,x)
    router=Router(read(PREV/'weights.json'),name)
    hp=cache/'writer.json'
    if not hp.exists():save(hp,prior.writer_headers(x,states,clips))
    headers=read(hp)
    warm=read(ROOT/'clips.json')['train'][0]
    prior.acoustic(x,x.audio(warm['path']),'Is music audible?')
    rows=[];times=[]
    for i,c in enumerate(clips):
        cid=c['id'];part=cache/(cid+'.json')
        if not part.exists():
            blob=(old.CACHE/'streams'/(cid+'-split.ogg')).read_bytes()
            assert old.sha(blob)==streams[cid]['split']['sha256']
            r=rollout(c,x,name,router,headers[cid],blob,i)
            r['gpu']=os.environ['CUDA_VISIBLE_DEVICES']
            save(part,r)
        r=read(part)
        rows.extend(r['rows']);times.extend(r['times'])
    for filename,data in [('scores.csv',rows),('timing.csv',times)]:
        save_rows(folder/filename,data)
        hashes[str(folder/filename)]=sha(folder/filename)
    save(folder/'headers.json',headers)
    hashes[str(folder/'headers.json')]=sha(folder/'headers.json')
    save(folder/'audit.json',dict(hashes=hashes,axes={s:v[2]['axis_sha256'] for s,v in states.items()},devices=sorted({read(cache/(c['id']+'.json'))['gpu'] for c in clips})))
    print(name,len(rows),len(times),'verified',flush=True)
if __name__=='__main__': main(sys.argv[1])

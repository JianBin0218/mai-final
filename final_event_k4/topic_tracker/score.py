"""Same stored first decision, Opus bytes and router; only the resolver differs."""
import hashlib,importlib.util,json,os,sys,time
from pathlib import Path
import torch
from tracker import Tracker
import resolver as baseline

D=Path('final_event_k4/topic_tracker');R=D.parent
sys.path.insert(0,str((R/'natural_dialog').resolve()))
spec=importlib.util.spec_from_file_location('native_reader',R/'natural_dialog/score.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
from common import read,save,sha,transcript,SEEDS
from routing import Router,unpack
from evaluate import old,save_rows
ARMS=('original','tracker','listen')

def run_clip(c,h,blob,x,model,router,i):
    results=[];cache={};offline=None
    for seed in SEEDS:
        pkt=bytes.fromhex(h[str(seed)])+c['writer'].encode()+b'\0'+blob
        assert len(pkt)<=24576
        m,source,_=unpack(pkt)
        k=i%3;order=ARMS[k:]+ARMS[:k]
        if i//3%2:order=order[::-1]
        for arm in order:
            hist=[(source,int(m>0))];state=None;feat=None
            for j,turn in enumerate(c['turns']):
                q=turn['question'];live=(seed==17)
                if live:torch.cuda.synchronize();start=time.perf_counter_ns()
                m,source,data=unpack(pkt)
                ref=None;label=None;neg=None;fired=False;kind='none';standalone=q
                if arm=='tracker':
                    if state is None:
                        state=Tracker();state.observe(*hist[0])
                    standalone,ref,label,neg,fired,kind=state.resolve(q)
                elif arm=='original':
                    standalone,label,neg,fired=baseline.resolve(hist,q)
                branch=router.decide(source,standalone,m,seed)[0] if arm!='listen' else 'audio'
                cpu=(time.perf_counter_ns()-start) if live else None
                encoded=0
                if branch=='audio':
                    prompt=transcript(hist,q)
                    if live:
                        if feat is None: feat=old.get_features(x,model,data);encoded=1
                        ans=reader.acoustic(x,feat,prompt)
                    elif prompt in cache:ans=cache[prompt]
                    else:
                        if offline is None:offline=old.get_features(x,model,data)
                        ans=reader.acoustic(x,offline,prompt)
                else:ans=int((m>0)^(branch=='opposite'))
                if state is not None:
                    before=time.perf_counter_ns() if live else 0
                    state.observe(q,ans)
                    if live:cpu+=time.perf_counter_ns()-before
                hist.append((q,ans))
                if live:
                    torch.cuda.synchronize();ms=(time.perf_counter_ns()-start)/1e6
                else:ms=None
                if branch=='audio':assert cache.setdefault(prompt,ans)==ans
                role=turn['role']
                truth=None if role is None or turn['invert'] is None else c['bits'][role]^turn['invert']
                results.append(dict(id=c['id'],group=c['group'],size=len(c['labels']),seed=seed,arm=arm,turn=j,
                     query=q,kind=turn['kind'],context=turn['context'],role=role,truth=truth,
                     target=c['labels'][role] if role is not None else None,gold_neg=turn['invert'],
                     intro_turn=c['intro_turns'][role] if role is not None else None,found_turn=ref,
                     label=label,neg=neg,rewrote=int(fired),resolution=kind,standalone=standalone,
                     branch=branch,answer=ans,ms=ms,cpu_ms=cpu/1e6 if live else None,encoded=encoded if live else None))
    return results

@torch.inference_mode()
def main(model):
    old.configure();locked=read(D/'frozen.json')
    assert all(sha(Path(p))==h for p,h in locked.items())
    stamp=hashlib.sha256(json.dumps(locked,sort_keys=True).encode()).hexdigest()
    folder=D/model;folder.mkdir(exist_ok=True)
    cache=R/'cache/topic_tracker'/stamp/model;cache.mkdir(exist_ok=True,parents=True)
    clips=read(D/'manifest.json');streams=read(D/'streams.json')
    x=old.get_model(model);states=old.frozen(model,x)
    router=Router(read(R/'adaptive_route/weights.json'),model)
    hp=cache/'headers.json'
    headers=read(hp) if hp.exists() else {}
    for clip in clips:
        if clip['id'] not in headers:
            headers.update(reader.writer_headers(x,states,[clip]))
            save(hp,headers)
    warm=read(R/'clips.json')['train'][0]
    reader.acoustic(x,x.audio(warm['path']),'Is there music?')
    results=[];devices=set()
    for i,c in enumerate(clips):
        cid=c['id'];part=cache/(cid+'.json')
        if not part.exists():
            blob=(old.CACHE/'streams'/(cid+'-split.ogg')).read_bytes()
            assert old.sha(blob)==streams[cid]['split']['sha256']
            save(part,dict(rows=run_clip(c,headers[cid],blob,x,model,router,i),gpu=os.environ['CUDA_VISIBLE_DEVICES']))
        r=read(part);results.extend(r['rows']);devices.add(r['gpu'])
    save_rows(folder/'scores.csv',results);save(folder/'headers.json',headers)
    save(folder/'audit.json',dict(stamp=stamp,devices=sorted(devices),hashes={f:sha(folder/f) for f in ['scores.csv','headers.json']},
         weights={s:[v[2]['source'],v[2]['axis_sha256']] for s,v in states.items()}))
    print(model,len(clips),len(results),'verified',flush=True)
if __name__=='__main__':main(sys.argv[1])

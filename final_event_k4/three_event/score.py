"""Write equal-budget packets once and execute five independent histories on the same clips."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import time
import torch

D=Path("final_event_k4/three_event")
R=D.parent
sys.path.insert(0,str((R/'referent_route').resolve()))
from resolver import resolve
sys.path.insert(0,str((R/'natural_dialog').resolve()))
spec=importlib.util.spec_from_file_location("locked_reader",R/'natural_dialog/score.py')
reader=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
from common import read,save,sha,transcript,SEEDS
from routing import Router,unpack
from evaluate import old,prepares,bf,save_rows

ARMS=('direct','axis','listen','axis_bit','wave_bit')

def timed(fn):
    torch.cuda.synchronize()
    start=time.perf_counter_ns()
    value=fn()
    torch.cuda.synchronize()
    return value,(time.perf_counter_ns()-start)/1e6

def write(x,states,c,i):
    path=c['path'];q=c['writer']
    assert sha(Path(path))==c['sha256']
    prepares(x)
    wave,ms=timed(lambda:reader.acoustic(x,x.audio(path),q))
    out={}
    for seed,(state,axis,_) in states.items():
        prepares(x)
        x.w.load_state_dict(state)
        z,common_ms=timed(lambda:x.write(path,[q])[0])
        assert len(z)==4
        def project():
            v=z.flatten().dot(axis['axis'])-axis['threshold']
            assert torch.isfinite(v)
            return bf(v).hex()
        def decode():
            return reader.acoustic(x,z,q)
        funcs=[('axis',project),('direct',decode)]
        result={key:timed(fn) for key,fn in (funcs if i%2 else funcs[::-1])}
        out[str(seed)]={'axis':result['axis'][0],'direct':result['direct'][0],'wave_bit':wave,
                        'writer_ms':common_ms,'axis_ms':result['axis'][1],'direct_ms':result['direct'][1],'wave_ms':ms}
    prepares(x)
    return out

def pack(headers,arm,source,blob):
    raw=bytes.fromhex(headers['axis'])
    if arm!='axis':
        if arm=='axis_bit': bit=int(struct.unpack('<f',b'\0\0'+raw)[0]>0)
        else: bit=int(headers['direct' if arm=='direct' else 'wave_bit'])
        raw=bytes((bit,0))
    return raw+source.encode()+b'\0'+blob

def unpack_arm(pkt,arm,typical):
    m,source,blob=unpack(pkt)
    if arm!='axis':
        assert pkt[:2] in (b'\0\0',b'\1\0')
        m=typical if pkt[0] else -typical
    return m,source,blob

def route(router,source,hist,q,arm,m,seed):
    if arm=='listen':return 'audio',q,None,None,False
    inp,event,neg,fired=resolve(hist,q)
    return router.decide(source,inp,m,seed)[0],inp,event,neg,fired

def run_clip(c,headers,blob,x,name,router,i):
    rows=[]; matched=[];costs=[]
    memo={}; offline=None
    for seed in SEEDS:
        h=headers[str(seed)];scale=router.fit['scale'][str(seed)]
        packets={arm:pack(h,arm,c['writer'],blob) for arm in ARMS}
        assert len({p[2:] for p in packets.values()})==1 and len(packets['axis'])<=24576
        k=i%len(ARMS)
        order=ARMS[k:]+ARMS[:k]
        ref=[]
        if i//len(ARMS)%2:order=order[::-1]
        for arm in order:
            packet=packets[arm]
            m,source,_=unpack_arm(packet,arm,scale)
            hist=[(source,int(m>0))]
            feat=None
            for t,turn in enumerate(c['turns']):
                q=turn['question'];live=seed==17
                if live:
                    torch.cuda.synchronize(); start=time.perf_counter_ns()
                margin,source,data=unpack_arm(packet,arm,scale)
                branch,inp,label,neg,fired=route(router,source,hist,q,arm,margin,seed)
                enc=0
                if branch=='audio':
                    prompt=transcript(hist,q)
                    if live:
                        if feat is None:feat=old.get_features(x,name,data);enc=1
                        ans=reader.acoustic(x,feat,prompt)
                    elif prompt in memo: ans=memo[prompt]
                    else:
                        if offline is None: offline=old.get_features(x,name,data)
                        ans=reader.acoustic(x,offline,prompt)
                else:ans=int((margin>0)^(branch=='opposite'))
                if live:
                    torch.cuda.synchronize()
                    ms=(time.perf_counter_ns()-start)/1e6
                    costs.append(dict(id=c['id'],group=c['group'],turn=t,arm=arm,context=turn['context'],ms=ms,encoded=enc))
                if branch=='audio':assert memo.setdefault(prompt,ans)==ans
                role=turn['role']; truth=(c['bits'][role]^turn['invert']) if role is not None else None
                row=dict(id=c['id'],group=c['group'],turn=t,arm=arm,seed=seed,context=turn['context'],role=role,invert=turn['invert'],
                         query=q,input=inp,label=label,pred_neg=neg,fired=int(fired),goal=c['labels'][role] if role is not None else None,
                         previous=hist[-1][1],branch=branch,answer=ans,truth=truth)
                rows.append(row)
                if arm=='listen':ref.append((q,ans,row))
                hist.append((q,ans))
        hist=[(c['writer'],h['wave_bit'])]
        for q,ans,row in ref:
            for arm in ARMS:
                m,source,_=unpack_arm(packets[arm],arm,scale)
                branch,*_=route(router,source,hist,q,arm,m,seed)
                a=ans if branch=='audio' else int((m>0)^(branch=='opposite'))
                matched.append(dict(id=c['id'],group=c['group'],seed=seed,turn=row['turn'],arm=arm,branch=branch,answer=a,truth=row['truth'],context=row['context']))
            hist.append((q,ans))
    return dict(rows=rows,matched=matched,costs=costs,gpu=os.environ['CUDA_VISIBLE_DEVICES'])

@torch.inference_mode()
def main(name):
    old.configure()
    locked=read(D/'frozen.json')
    assert all(sha(Path(p))==h for p,h in locked.items())
    stamp=hashlib.sha256(json.dumps(locked,sort_keys=True).encode()).hexdigest()
    cache=R/'cache/three_event'/stamp/name;cache.mkdir(exist_ok=True,parents=True)
    dest=D/name;dest.mkdir(exist_ok=True)
    clips=read(D/'manifest.json'); streams=read(D/'streams.json')
    x=old.get_model(name); states=old.frozen(name,x)
    router=Router(read(R/'adaptive_route/weights.json'),name)
    warm=read(R/'clips.json')['train'][0]
    reader.acoustic(x,x.audio(warm['path']),'Was there music?')
    headers={};rows=[];matched=[];costs=[];devices=set()
    for i,c in enumerate(clips):
        cid=c['id'];hp=cache/(cid+'.header.json');cp=cache/(cid+'.json')
        if not hp.exists():save(hp,write(x,states,c,i))
        headers[cid]=read(hp)
        if not cp.exists():
            blob=(old.CACHE/'streams'/(cid+'-split.ogg')).read_bytes()
            assert old.sha(blob)==streams[cid]['split']['sha256']
            save(cp,run_clip(c,headers[cid],blob,x,name,router,i))
        r=read(cp);rows.extend(r['rows']);matched.extend(r['matched']);costs.extend(r['costs']);devices.add(r['gpu'])
    save(dest/'headers.json',headers)
    for file,data in [('scores.csv',rows),('timing.csv',costs),('matched.csv',matched)]:save_rows(dest/file,data)
    files=['headers.json','scores.csv','timing.csv','matched.csv']
    save(dest/'audit.json',dict(stamp=stamp,devices=sorted(devices),weights={s:[v[2]['source'],v[2]['axis_sha256']] for s,v in states.items()},
                                hashes={f:sha(dest/f) for f in files}))
    print(name,len(clips),len(rows),'rollout responses',flush=True)
if __name__=='__main__':main(sys.argv[1])

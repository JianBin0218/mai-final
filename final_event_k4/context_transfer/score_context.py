"""Independently roll out each frozen policy, then replace acoustic features on the B turns."""
import hashlib,json,os,sys,time
from pathlib import Path
import torch
D=Path('final_event_k4/context_transfer')
sys.path.insert(0,str((D.parent/'resolved_reader').resolve()))
from run_reader import Tracker, Router, SEEDS, old, read, reader, save, save_rows, sha, transcript, unpack

ARMS=('raw_history','full_history','raw_only','full_only','always_raw_history','always_full_only','symbolic_full_only')

def run_clip(c, header, x, router, model, blob, donor, index, first_bit):
    rows=[];memo={}; controls=[]; histories=[]
    offline=None
    for seed_index,seed in enumerate(SEEDS):
        axis_record=bytes.fromhex(header[str(seed)])+c['writer'].encode()+b'\0'+blob
        assert len(axis_record)<=24576
        start_arm=(index+seed_index)%len(ARMS)
        order=ARMS[start_arm:]+ARMS[:start_arm]
        if (index//len(ARMS))%2:order=order[::-1]
        for arm in order:
            symbolic=arm=='symbolic_full_only'
            record=bytes((first_bit,0))+axis_record[2:] if symbolic else axis_record
            def unpack_current():
                m,q,data=unpack(record)
                if symbolic:
                    scale=router.fit['scale'][str(seed)]
                    m=scale if record[0] else -scale
                return m,q,data
            live=seed==17
            margin,source,_=unpack_current()
            history=[(source,int(margin>0))]
            state=None; feat=None
            for j,t in enumerate(c['turns']):
                raw=t['question']
                if live:torch.cuda.synchronize();start=time.perf_counter_ns()
                margin,source,data=unpack_current()
                if state is None:
                    state=Tracker();state.observe(*history[0])
                full,ref,label,neg,fired,kind=state.resolve(raw)
                branch=router.decide(source,full,margin,seed)[0] if not arm.startswith('always_') else 'audio'
                active=full if 'full_' in arm else raw
                audio=branch=='audio'
                if audio:
                    prompt=transcript([] if arm.endswith('_only') else history,active)
                    if live:
                        if feat is None:feat=old.get_features(x,model,data)
                        ans=reader.acoustic(x,feat,prompt)
                    elif prompt in memo:ans=memo[prompt]
                    else:
                        if offline is None:offline=old.get_features(x,model,data)
                        ans=reader.acoustic(x,offline,prompt)
                else:ans=int((margin>0)^(branch=='opposite'))
                state.observe(raw,ans);history.append((raw,ans))
                if live:
                    torch.cuda.synchronize();ms=(time.perf_counter_ns()-start)/1e6
                else:ms=None
                if audio:
                    assert memo.setdefault(prompt,ans)==ans
                    if live and t['context'] and t['role']==1:
                        controls.append((len(rows),prompt))
                        if arm in ('raw_history','full_history'):
                            before=history[:-1].copy()
                            assert c['turns'][0]['kind']=='intro_B' and before[1][0]==c['turns'][0]['question']
                            for forced in (0,1):
                                before[1]=(before[1][0],forced)
                                histories.append((len(rows),forced,transcript(before,active)))
                rows.append(dict(id=c['id'],parent=c['parent'],room=c['room'],script=c['script'],seed=seed,arm=arm,
                    turn=j,role=t['role'],kind=t['kind'],context=t['context'],negative=t['invert'],
                    truth=c['bits'][t['role']]^t['invert'],answer=ans,ms=ms,branch=branch,
                    raw=raw,full=full,active=active if audio else '',rewrite=int(fired),antecedent=ref,
                    history_answers=''.join(str(a) for _,a in history[:-1]),swapped=None,prior_no=None,prior_yes=None))
    other=old.get_features(x,model,donor); counterfactual={}
    for i,prompt in controls:
        if prompt not in counterfactual:counterfactual[prompt]=reader.acoustic(x,other,prompt)
        rows[i]['swapped']=counterfactual[prompt]
    own=old.get_features(x,model,blob)
    for i, forced, prompt in histories:
        if prompt not in memo:memo[prompt]=reader.acoustic(x,own,prompt)
        rows[i]['prior_yes' if forced else 'prior_no']=memo[prompt]
    return rows

@torch.inference_mode()
def main(model):
    old.configure();locked=read(D/'frozen.json')
    assert all(sha(Path(p))==v for p,v in locked.items())
    stamp=sha(D/'frozen.json')
    cache=D.parent/'cache/context_transfer'/stamp/model;cache.mkdir(parents=True,exist_ok=True)
    out=D/model;out.mkdir(exist_ok=True)
    clips=read(D/'manifest.json');streams=read(D/'streams.json')
    x=old.get_model(model);states=old.frozen(model,x)
    router=Router(read(D.parent/'adaptive_route/weights.json'),model)
    warm=read(D.parent/'clips.json')['train'][0]
    reader.acoustic(x,x.audio(warm['path']),'Is there music?')
    def load_stream(cid):
        blob=(old.CACHE/'streams'/(cid+'-split.ogg')).read_bytes()
        assert old.sha(blob)==streams[cid]['split']['sha256']
        return blob
    rows=[];devices=set();headers={}
    for i,c in enumerate(clips):
        cid=c['id'];part=cache/(cid+'.json')
        if not part.exists():
            assert sha(Path(c['path']))==c['sha256']
            h=reader.writer_headers(x,states,[c])[cid]
            blob=load_stream(cid)
            first_bit=reader.acoustic(x,old.get_features(x,model,blob),c['writer'])
            rr=run_clip(c,h,x,router,model,blob,load_stream(c['donor']),i,first_bit)
            h=dict(h,opus_native=first_bit)
            save(part,dict(rows=rr,header=h,device=os.environ['CUDA_VISIBLE_DEVICES']))
        res=read(part);rows.extend(res['rows']);headers[cid]=res['header'];devices.add(res['device'])
    save_rows(out/'scores.csv',rows);save(out/'headers.json',headers)
    save(out/'audit.json',dict(stamp=stamp,devices=sorted(devices),rows=len(rows),
         files={f:sha(out/f) for f in ('scores.csv','headers.json')},
         writer_axes={s:[v[2]['source'],v[2]['axis_sha256']] for s,v in states.items()}))
    print(model,len(rows),'turns complete',flush=True)
if __name__=='__main__':main(sys.argv[1])

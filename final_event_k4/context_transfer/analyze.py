"""Verify every room/clip/turn/seed pairing and estimate uncertainty over intact rooms."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from donor_controls import matched_windows

D=Path('final_event_k4/context_transfer')
ARMS=['raw_history','full_history','raw_only','full_only','always_raw_history','always_full_only','symbolic_full_only']
MODELS={'qwen':'Qwen2-Audio','dasheng':'MiDashengLM','voxtral':'Voxtral'}
KEY=['room','parent','id','seed','turn']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def load(model,clips):
    out=D/model;a=read(out/'audit.json')
    assert a['stamp']==sha(D/'frozen.json') and all(sha(out/f)==v for f,v in a['files'].items())
    f=pd.read_csv(out/'scores.csv',keep_default_na=True,dtype={'history_answers':str})
    expected={(c['id'],s,arm,i) for c in clips for s in [17,23,41] for arm in ARMS for i in range(len(c['turns']))}
    assert len(f)==len(expected)==a['rows'] and set(f[['id','seed','arm','turn']].itertuples(index=False,name=None))==expected
    clips_by_id={c['id']:c for c in clips}
    for r in f.itertuples():
        c=clips_by_id[r.id];t=c['turns'][r.turn]
        assert (r.truth,r.raw,r.kind,r.parent,r.room)==(c['bits'][t['role']]^t['invert'],t['question'],t['kind'],c['parent'],c['room'])
    own=f.arm.isin(['raw_history','full_history']);b=(f.role==1)&(f.context==1)
    audio=f.branch=='audio';live=f.seed==17
    for col,mask in [('ms',live),('swapped',b&audio&live),('prior_no',b&audio&live&own),('prior_yes',b&audio&live&own)]:
        assert f[col].notna().equals(mask),col
    assert f.ms.dropna().gt(0).all() and f[f.arm.str.startswith('always_')].branch.eq('audio').all()
    assert (f.loc[audio & f.arm.str.contains('full_'),'active']==f.loc[audio & f.arm.str.contains('full_'),'full']).all()
    assert (f.loc[audio & ~f.arm.str.contains('full_'),'active']==f.loc[audio & ~f.arm.str.contains('full_'),'raw']).all()
    for col in ['branch','full']:
        assert (f[f.arm.isin(ARMS[:4])].groupby(KEY)[col].nunique()==1).all()
    f['accuracy']=100*(f.answer==f.truth)
    f['read_pct']=100*audio;f['changed_pct']=100*(audio&f.arm.str.contains('full_')&(f.raw!=f.full))
    f['correct_ref']=100*(f.antecedent==f.role.map({0:0,1:1,2:3})).astype(float).where(f.context==1)
    f['acoustic_drop']=100*((f.answer==f.truth).astype(int)-(f.swapped==f.truth).astype(int)).where(f.swapped.notna())
    f['both_correct']=100*((f.answer==f.truth)&(f.swapped==1-f.truth)).astype(float).where(f.swapped.notna())
    f['prior_effect']=100*(f.prior_yes-f.prior_no)*(1-2*f.negative)
    return f

def main():
    lock=read(D/'frozen.json');assert all(sha(Path(p))==v for p,v in lock.items())
    clips=read(D/'manifest.json');byid={c['id']:c for c in clips}
    for c in clips:
        d=byid[c['donor']];assert d['donor']==c['id'] and d['parent']==c['parent'] and d['bits']==[c['bits'][0],1-c['bits'][1],c['bits'][2]]
    matched=matched_windows(D,clips)
    rooms=sorted({c['room'] for c in clips})
    ix=np.random.default_rng(306822).integers(0,len(rooms),(20000,len(rooms)))
    def ci(delta):
        by=delta.dropna().groupby(level='room').agg(['sum','count']).reindex(rooms).fillna(0)
        n=by['count'].to_numpy()[ix].sum(1);z=by['sum'].to_numpy()[ix].sum(1)
        if not n.any():return (np.nan,)*3
        return delta.mean(),*np.quantile(z[n>0]/n[n>0],[.025,.975])
    summary=[];contrasts=[]
    comparisons=[('full_history','raw_history'),('full_only','full_history'),('full_only','raw_history'),
                 ('raw_only','raw_history'),('full_only','raw_only'),('full_only','always_raw_history'),('full_only','always_full_only'),('full_only','symbolic_full_only')]
    for model in MODELS:
        f=load(model,clips);ctx=f[f.context==1];b=ctx[ctx.role==1]
        scopes={'all':f,'A':ctx[ctx.role==0],'B':b,'C':ctx[ctx.role==2],'positive_B':b[b.negative==0],
                'B_same_other_classes':b[b.id.isin(matched)],'B_changed_other_classes':b[~b.id.isin(matched)],
                **{kind:g for kind,g in b.groupby('kind')},**{f'B_{s}':g for s,g in b.groupby('seed')}}
        for scope,z in scopes.items():
            for arm,part in z.groupby('arm'):
                r=dict(model=model,scope=scope,arm=arm,positions=len(part[['id','turn']].drop_duplicates()),
                       observations=len(part),timed=part.ms.notna().sum(),donors=part.swapped.notna().sum())
                for met in ['accuracy','read_pct','ms','changed_pct','correct_ref','acoustic_drop','both_correct','prior_effect']:
                    r[met],r[met+'_lo'],r[met+'_hi']=ci(part.set_index(KEY)[met])
                summary.append(r)
            for met in ['accuracy','ms','read_pct','acoustic_drop','prior_effect']:
                wide=z.pivot(index=KEY,columns='arm',values=met)
                for a,b0 in comparisons:
                    delta=wide[a]-wide[b0]
                    if delta.notna().any():
                        val,lo,hi=ci(delta)
                        contrasts.append(dict(model=model,scope=scope,arm=a,base=b0,metric=met,delta=val,lo=lo,hi=hi))
                if met=='accuracy':
                    val,lo,hi=ci((wide.full_only-wide.raw_only)-(wide.full_history-wide.raw_history))
                    contrasts.append(dict(model=model,scope=scope,arm='rewrite_by_history_removal',base='interaction',metric=met,delta=val,lo=lo,hi=hi))
    s=pd.DataFrame(summary).set_index(['model','scope','arm']);v=pd.DataFrame(contrasts).set_index(['model','scope','arm','base','metric'])
    s.to_csv(D/'summary.csv');v.to_csv(D/'contrasts.csv')
    print('Verified',len(clips),'windows from',len(rooms),'rooms;',int(s.xs('all',level='scope').observations.sum()),'dialogue answers')
    for m in MODELS:
        print(m,'B:',s.loc[(m,'B'),['accuracy','ms','acoustic_drop','prior_effect']].round(2).to_dict('index'))
if __name__=='__main__':main()

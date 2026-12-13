"""Paired inference at the unit of independent texts and source octets."""
import hashlib
import json
import struct
from pathlib import Path
import numpy as np
import pandas as pd

D=Path('final_event_k4/three_event')
MODELS={'qwen':'Qwen2-Audio','dasheng':'MiDashengLM','voxtral':'Voxtral'}
ARMS={'direct':'直接 Yes/No','axis':'完整座標','axis_bit':'座標只留正負','wave_bit':'完整音訊的 Yes/No','listen':'直接重聽'}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def summarize():
    manifest=read(D/'manifest.json');lock=read(D/'frozen.json')
    assert all(sha(Path(p))==h for p,h in lock.items())
    stamp=hashlib.sha256(json.dumps(lock,sort_keys=True).encode()).hexdigest()
    truth={v['id']:v['bits'][0] for v in manifest}
    timing=[];scores=[];matched=[];sheaders=[]
    for m in MODELS:
        p=D/m;aud=read(p/'audit.json')
        assert aud['stamp']==stamp and all(sha(p/f)==h for f,h in aud['hashes'].items())
        for name,dst in [('timing',timing),('scores',scores),('matched',matched)]:
            z=pd.read_csv(p/(name+'.csv'),dtype={'id':str}).assign(model=m)
            assert set(z.id)==set(truth) and set(z.arm)==set(ARMS)
            assert len(z)==len(truth)*6*len(ARMS)*(1 if name=='timing' else 3)
            dst.append(z)
        for cid,hs in read(p/'headers.json').items():
            for seed,h in hs.items():
                axis=struct.unpack('<f',b'\0\0'+bytes.fromhex(h['axis']))[0]>0
                sheaders.append(dict(model=m,id=cid,seed=int(seed),axis=int(axis),direct=h['direct'],wave_bit=h['wave_bit'],
                                     truth=truth[cid],writer_ms=h['writer_ms'],axis_ms=h['axis_ms'],direct_ms=h['direct_ms'],wave_ms=h['wave_ms']))
    frame=pd.concat(scores,ignore_index=True);time=pd.concat(timing,ignore_index=True)
    shadow=pd.concat(matched,ignore_index=True)
    heads=pd.DataFrame(sheaders)
    keys=['model','id','turn','arm','seed']
    assert not frame.duplicated(keys).any() and not shadow.duplicated(keys).any()
    frame=frame.merge(time.assign(seed=17)[keys+['ms','encoded']],on=keys,how='left',validate='one_to_one')
    for f in [frame,shadow]:
        f['accuracy']=(f.answer==f.truth).astype(float).where(f.truth.notna())*100
        f['audio']=(f.branch=='audio').astype(float)*100
        assert f[f.arm=='listen'].audio.eq(100).all()
    frame['sem_ok']=((frame.fired==1) & (frame.label==frame.goal)
                      & (frame.pred_neg.map({True:1,False:0,'True':1,'False':0})==frame['invert'])).astype(float)*100
    style_map={c['id']:c['style'] for c in manifest}
    frame['style']=frame.id.map(style_map)
    frame.groupby(['model','style','context','arm'])[['accuracy','audio','ms']].mean().to_csv(D/'by_style.csv')
    ix=np.random.default_rng(434001).integers(0,20,(20000,20))
    def interval(delta):
        g=delta.dropna().groupby(level='group').agg(['sum','count']).reindex(range(20)).fillna(0)
        a,b=g['sum'].to_numpy()[ix].sum(1),g['count'].to_numpy()[ix].sum(1)
        lo,hi=np.quantile(a[b>0]/b[b>0],[.025,.975])
        return delta.mean(),lo,hi
    def sub(f,scope):
        if scope=='context':return f[f.context==1]
        if scope=='explicit':return f[f.context==0]
        if scope in 'ABC' and len(scope)==1:return f[(f.context==1)&(f.role=='ABC'.index(scope))]
        return f
    summ=[];contrasts=[];seeds=[];resolution=[];opening=[]
    pairs=[('axis','direct'),('axis_bit','direct'),('axis','axis_bit'),('axis','wave_bit'),('axis','listen'),('direct','listen')]
    for m in MODELS:
        sm=frame[frame.model==m]
        for scope in ['all','context','explicit','A','B','C']:
            z=sub(sm,scope)
            if not len(z):continue
            for a,v in z.groupby('arm'):
                summ.append(dict(model=m,scope=scope,arm=a,positions=len(v.drop_duplicates(['id','turn'])),
                                 scorable=len(v[v.truth.notna()].drop_duplicates(['id','turn'])),
                                 accuracy=v.accuracy.mean(),audio=v.audio.mean(),ms=v.ms.mean()))
            for metric in ['accuracy','audio','ms']:
                tab=z.pivot(index=['group','id','turn','seed'],columns='arm',values=metric)
                for a,b in pairs:
                    mean,lo,hi=interval(tab[a]-tab[b])
                    contrasts.append(dict(model=m,scope=scope,metric=metric,a=a,b=b,mean=mean,low=lo,high=hi))
        hc=sm[(sm.arm=='axis')&(sm.context==1)&sm.truth.notna()]
        for role,s in hc.groupby('role'):
            resolution.append(dict(model=m,role='ABC'[int(role)],n=len(s)//3,fired=100*s.fired.mean(),correct_rewrite=s.sem_ok.mean(),reuse=100-s.audio.mean()))
        for (seed,a),v in sm[sm.context==1].groupby(['seed','arm']):seeds.append(dict(model=m,seed=int(seed),arm=a,accuracy=v.accuracy.mean(),audio=v.audio.mean()))
        h=heads[heads.model==m]
        opening.append(dict(model=m,axis_acc=100*(h.axis==h.truth).mean(),direct_acc=100*(h.direct==h.truth).mean(),wave_acc=100*(h.wave_bit==h.truth).mean(),
                            disagreement=100*(h.axis!=h.direct).mean(),writer_ms=h.writer_ms.mean(),axis_extra_ms=h.axis_ms.mean(),direct_extra_ms=h.direct_ms.mean(),wave_total_ms=h.wave_ms.mean()))
    summary=pd.DataFrame(summ);comp=pd.DataFrame(contrasts)
    for name,v in [('outcomes',summary),('contrasts',comp),('by_seed',pd.DataFrame(seeds)),('resolution',pd.DataFrame(resolution)),('opening',pd.DataFrame(opening))]:
        v.to_csv(D/(name+'.csv'),index=False)
    # One archive write followed by its entire six-turn query sequence, seed 17.
    times=time.groupby(['model','id','arm'],as_index=False).ms.sum().rename(columns={'ms':'followup_ms'})
    joined=times.merge(heads[heads.seed==17],on=['model','id'],validate='many_to_one')
    joined['write_ms']=np.select([joined.arm=='direct',joined.arm.isin(['axis','axis_bit'])],
                                  [joined.writer_ms+joined.direct_ms,joined.writer_ms+joined.axis_ms],
                                  default=joined.wave_ms)
    joined['session_ms']=joined.write_ms+joined.followup_ms
    joined.groupby(['model','arm'])[['write_ms','followup_ms','session_ms']].mean().to_csv(D/'session_cost.csv')
    # Hold exact utterance, dialogue history and direct cache's branch fixed.
    # Only the original answer's sign is exchanged; an audio branch is untouched.
    fixed=shadow[(shadow.arm=='direct') & (shadow.context==1) & shadow.truth.notna()].merge(
        heads[['model','id','seed','axis','direct']],on=['model','id','seed'],validate='many_to_one')
    fixed['axis_on_direct_branch']=np.where(fixed.branch=='audio',fixed.answer,
        fixed['axis'].astype(bool) ^ (fixed.branch=='opposite'))
    fixed['gain']=100*((fixed.axis_on_direct_branch==fixed.truth).astype(int)-(fixed.answer==fixed.truth).astype(int))
    attribution=[]
    for m,z in fixed.groupby('model'):
        z=z.set_index(['group','id','seed','turn'])
        mean,low,high=interval(z.gain)
        attribution.append(dict(model=m,delta=mean,low=low,high=high,reuse=100*(z.branch!='audio').mean(),
                                changed_answers=100*(z.axis_on_direct_branch!=z.answer).mean()))
    pd.DataFrame(attribution).to_csv(D/'fixed_branch.csv',index=False)
    # Sensitivity including every ambiguous turn, allowing any possible binary truth.
    bounds=[]
    for m in MODELS:
        for scope in ('context','all'):
            z=sub(frame[(frame.model==m) & frame.arm.isin(['axis','direct'])],scope)
            tab=z.pivot(index=['id','turn','seed'],columns='arm',values='answer')
            gold=z[z.arm=='axis'].set_index(['id','turn','seed']).truth.reindex(tab.index)
            known=gold.notna()
            net=(tab.loc[known,'axis']==gold[known]).sum()-(tab.loc[known,'direct']==gold[known]).sum()
            differing=(tab.loc[~known,'axis']!=tab.loc[~known,'direct']).sum()
            bounds.append(dict(model=m,scope=scope,low=100*(net-differing)/len(tab),high=100*(net+differing)/len(tab)))
    pd.DataFrame(bounds).to_csv(D/'ambiguous_bounds.csv',index=False)
    matched_table=shadow[shadow.context==1].groupby(['model','arm'])[['accuracy','audio']].mean()
    matched_table.to_csv(D/'matched_context.csv')
    n=len(manifest); pos=frame[(frame.model=='qwen')&(frame.seed==17)&(frame.arm=='axis')]
    ns=len(pos);nc=len(pos[pos.context==1]); valid=pos.truth.notna().sum()
    lines=['# 三事件盲寫對話與等量答案快取','',f'{n} 段 FSD50K 自然錄音、20 個來源八元組、40 個對話版本，每組以八段不同上傳者的錄音覆蓋三個標記事件的全部有無組合。共 {ns} 個追問位置，其中 {nc} 個依賴前文。全部有 {valid} 個可計準確率，需要前文的有 {len(pos[(pos.context==1) & pos.truth.notna()])} 個可計準確率；讀取成本涵蓋全部位置。每組有兩種語言版本，各用在四段錄音上；每種版本內，三個事件各自及兩兩的真值皆平衡。每個 seed、方法與模型均遍歷整批錄音。','',
    'Gemma-3n-E4B-it 在本機僅依三個概念與訪談提綱撰寫英文對話。其輸入不含錄音、答案、還原詞表、路由及受測模型的輸出。事件引入使用 Gemma 與盲寫的 Llama-3.2-1B-Instruct 原句。後四題由 Gemma 撰寫；描述版作者可見事件名稱，指涉版在獨立一輪生成時只看三個話題的對話位置。語意審核在測試模型推論前完成，保留原文與候選版本。這是獨立模型撰寫、有受控提綱的對話。所有方法接收相同逐字問句，各自的 Yes/No 會加入後續歷史。','',
    '由相同 K=4 writer 產生首題記憶。直接快取保存原生 reader 的 Yes/No；完整座標保存投影的 BF16 數。座標只留正負與直接答案皆把符號配上訓練時的典型強度，交給相同的凍結路由。另測用原始音訊取得首題 Yes/No，以及每題重聽。所有方法的兩位元組欄位、問題字串與 Opus 合計不超過 24 KiB，四種可重用方法均使用逐位元相同的還原器和路由權重。讀取成本使用 seed 17 的同步實測；準確率和重聽率使用 seed 17、23、41。','']
    def table(scope):
        items=['|模型|方法|準確率 %|重聽率 %|平均 ms/題|','|---|---|---:|---:|---:|']
        for m in MODELS:
            for a,display in ARMS.items():
                r=summary.query('model==@m and scope==@scope and arm==@a').iloc[0]
                items.append(f"|{MODELS[m]}|{display}|{r.accuracy:.1f}|{r.audio:.1f}|{r.ms:.1f}|")
        return items
    for scope,title in [('context','需要前文'),('all','整場追問')]:
        lines+=['## '+title,'']+table(scope)+['','完整座標減直接 Yes/No。95% 區間用 20,000 次配對來源八元組重抽，所有文字、錄音、seed、方法一同抽樣。','','|模型|準確率差（百分點）|重聽率差（百分點）|讀取時間差（ms）|','|---|---:|---:|---:|']
        for m in MODELS:
            cells=[]
            for metric in ['accuracy','audio','ms']:
                r=comp.query("model==@m and scope==@scope and a=='axis' and b=='direct' and metric==@metric").iloc[0]
                cells.append(f'{r["mean"]:+.1f} [{r.low:+.1f}, {r.high:+.1f}]')
            lines.append('|'+ '|'.join([MODELS[m],*cells])+'|')
        lines+=['']
    lines+=['## 指到哪一個聲音','','只看需要前文、有可判定目標的回合。A 是開場事件，B、C 是第二、第三個引入的事件。各格為直接 Yes/No → 完整座標準確率。','','|模型|回到 A|轉問 B|轉問 C|','|---|---:|---:|---:|']
    for m in MODELS:
        cells=[]
        for scope in 'ABC':
            z=summary.query('model==@m and scope==@scope').set_index('arm')
            cells.append(f"{z.loc['direct','accuracy']:.1f} → {z.loc['axis','accuracy']:.1f}%")
        lines.append('|'+ '|'.join([MODELS[m],*cells])+'|')
    lines+=['','寫入時間另列於 opening.csv，純讀取時間含封包拆解、還原與路由、必要的解碼及回答；同一方法可在對話內重用聲學特徵。錄音依 FSD50K 標籤計分，未標註視為缺席。時間區間條件於單張共享 GPU 與當時負載。matched_context.csv 固定同一份直接重聽歷史；contrasts.csv 包含座標只留正負、相對強度的消融與各角色的成對區間。']
    lines+=['','## 效益歸因','','需要前文的回合。固定路徑欄在相同聲學回答和相同直接答案路由下，只替換首題答案的正負。其他欄位容許方法走自己的路。以下為準確率差的百分點與配對 95% 區間。','','|模型|直接快取減重聽|座標只留正負減直接快取|完整座標減只留正負|固定路徑換首答正負|','|---|---:|---:|---:|---:|']
    for m in MODELS:
        cells=[]
        for a,b in [('direct','listen'),('axis_bit','direct'),('axis','axis_bit')]:
            r=comp.query("model==@m and scope=='context' and metric=='accuracy' and a==@a and b==@b").iloc[0]
            cells.append(f'{r["mean"]:+.1f} [{r.low:+.1f}, {r.high:+.1f}]')
        r=next(v for v in attribution if v['model']==m)
        cells.append(f"{r['delta']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}]")
        lines.append('|'+ '|'.join([MODELS[m],*cells])+'|')
    lines+=['','## 一次寫入加六次追問','','seed 17 平均毫秒／錄音。此表加總建立首答與六次實測讀取；共用的 Opus 編碼、磁碟 I/O 和模型載入均排除。同一 writer 的直接快取多做一次原生 reader 判答，投影座標可以直接由四個向量取得。','','|模型|方法|首答寫入|六次追問|合計|','|---|---|---:|---:|---:|']
    total=joined.groupby(['model','arm'])[['write_ms','followup_ms','session_ms']].mean()
    for m in MODELS:
        for a in ['direct','axis','wave_bit','listen']:
            r=total.loc[(m,a)]
            lines.append(f"|{MODELS[m]}|{ARMS[a]}|{r.write_ms:.1f}|{r.followup_ms:.1f}|{r.session_ms:.1f}|")
    lines+=['','每種引入順序的三個聲音指的是談話主題；只有八分之一的錄音同時具有三個標籤。by_style.csv 分列兩種措辭，ambiguous_bounds.csv 報告在所有無法判定的回合允許任意二元真值時的全樣本差值範圍，這個敏感度範圍不含抽樣不確定性。']
    rr=pd.DataFrame(resolution)
    semantic=rr[rr.model=='qwen'].set_index('role')
    lines+=['','## 還原器的限制','','完整還原須同時觸發改寫、選對 FSD 事件並保留肯否極性。三個模型共用還原器及逐字追問；本批的還原診斷相同。','','|指涉對象|可計分位置|完整還原率|','|---|---:|---:|']
    for role,r in semantic.iterrows():
        lines.append(f"|{role}|{int(r['n'])}|{r.correct_rewrite:.1f}%|")
    lines+=['','例如依序問到玻璃、敲擊、餐具，再回問「the sound we talked about in the middle」時，凍結還原器將問題指向玻璃。此處的還原率是目標與極性的診斷，最終模型仍可藉由重聽完整對話回答。等量封包下，完整座標相對同一 latent 的直接 Yes/No 快取，在主要回合的三個準確率差區間皆含零；座標在寫入階段可省去一次原生 reader 解碼。']
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('All five methods and three checkpoints verified.')
if __name__=='__main__':summarize()

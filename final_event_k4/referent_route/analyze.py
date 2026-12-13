"""Aggregate real rollouts, check packet integrity and bootstrap paired quartet differences."""
import csv, json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib

D=Path('final_event_k4/referent_route')
MODELS={'qwen':'Qwen2-Audio','dasheng':'MiDashengLM','voxtral':'Voxtral'}
ARMS={'original':'原路由','rewrite':'還原＋路由','listen':'直接重聽'}
SUBSETS={'全部':None,'需要前文':1,'可獨立理解':0}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def tables():
    clips=json.loads((D/'manifest.json').read_text())
    scripts={(c['group'],c['story']):c for c in clips}
    groups=sorted({c['group'] for c in clips})
    boot=np.random.default_rng(9987126).integers(0,len(groups),(20000,len(groups)))
    rows=[]; contrasts=[]; diagnostics=[]; seeds=[]; role_metrics=[]; context_rows=[]
    count={k:sum(1 for c in clips for t in c['turns'] if v is None or t['context']==v) for k,v in SUBSETS.items()}
    for model in MODELS:
        folder=D/model
        audit=json.loads((folder/'audit.json').read_text())
        assert all(sha(Path(f))==h for f,h in audit['hashes'].items())
        s=pd.read_csv(folder/'scores.csv',dtype={'id':str})
        tm=pd.read_csv(folder/'timing.csv',dtype={'id':str})
        key=['id','turn','arm','seed']
        assert not s.duplicated(key).any() and set(s.seed)=={17,23,41}
        assert len(s)==count['全部']*9 and len(tm)==count['全部']*3
        assert set(s.id)=={c['id'] for c in clips}
        s['acc']=100*(s.answer==s.truth).astype(float)
        s['audio']=100*(s.branch=='audio').astype(float)
        s=s.merge(tm[['id','turn','arm','ms']].assign(seed=17),on=key,how='left',validate='one_to_one')
        assert s[s.seed==17].ms.notna().all()
        assert (s[s.arm=='listen'].audio==100).all()
        s['inferred_neg']=s.predicted_invert.map({'True':1,'False':0, True:1, False:0})
        context_rows.append(s[s.context==1].assign(model=model)[['model','id','group','story','turn','seed','arm','previous','question','router_query','rewritten','referent','target','predicted_invert','invert','branch','answer','truth','ms']])
        rewritten=s[(s.arm=='rewrite') & (s.context==1)].copy()
        rewritten['linked']=rewritten.referent==rewritten.target
        rewritten['faithful']=rewritten.linked & (rewritten.inferred_neg==rewritten.invert) & (rewritten.rewritten==1)
        for role,z in [('全部',rewritten),*rewritten.groupby('role')]:
            diagnostics.append(dict(model=model,role=role,coverage=100*z.rewritten.mean(),linked=100*z.linked.mean(),faithful=100*z.faithful.mean()))
        for scope,ctx in SUBSETS.items():
            z=s if ctx is None else s[s.context==ctx]
            for arm,a in z.groupby('arm'):
                rows.append(dict(model=model,scope=scope,arm=arm,accuracy=a.acc.mean(),audio=a.audio.mean(),ms=a.ms.mean(),n=count[scope]))
                for seed,v in a.groupby('seed'):
                    seeds.append(dict(model=model,scope=scope,arm=arm,seed=int(seed),accuracy=v.acc.mean(),audio=v.audio.mean()))
                if ctx==1:
                    for role,v in a.groupby('role'):
                        role_metrics.append(dict(model=model,arm=arm,role=role,accuracy=v.acc.mean(),audio=v.audio.mean(),ms=v.ms.mean()))
            for base in ('original','listen'):
                for metric in ('acc','audio','ms'):
                    a=z.pivot(index=['group','id','turn','seed'],columns='arm',values=metric)
                    delta=(a.rewrite-a[base]).dropna()
                    g=delta.groupby(level='group').agg(['sum','count']).reindex(groups)
                    assert (g['count']>0).all()
                    means=g['sum'].to_numpy()[boot].sum(axis=1)/g['count'].to_numpy()[boot].sum(axis=1)
                    lo,hi=np.quantile(means,[.025,.975])
                    contrasts.append(dict(model=model,scope=scope,base=base,metric=metric,delta=delta.mean(),low=lo,high=hi))
    pd.concat(context_rows,ignore_index=True).to_csv(D/'context_turns.csv',index=False)
    obj=dict(clips=len(clips),groups=len(groups),scripts=len(scripts),counts=count,rows=rows,paired=contrasts,diagnostics=diagnostics,by_seed=seeds,by_referent=role_metrics)
    (D/'summary.json').write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    lines=['# 多輪聲音指涉還原與凍結路由','',
       f"{len(clips)} 段未參與本專案訓練或調整的 FSD50K 錄音，{len(groups)} 個四元組，每組包含兩種事件標記的四種有無組合。{len(scripts)} 段各自撰寫的英文對話，每段配置到兩份錄音。共 {count['全部']} 個追問位置，其中 {count['需要前文']} 個需要前文。這些是研究用編寫的自然措辭，沒有蒐集真人對話。缺少 FSD 標籤視為事件缺席。",'',
       '三組從相同的開場問題和封存答案出發，各自接續自己的回答。新方法以公開聲音詞彙、別名、提及順序和否定詞做 CPU 還原，遇到無法辨認的指涉可傳回原句。它只接收問答歷史與當前問句，沒有提供目標事件或人工指涉標記。聲學回退一律收到自己實際經歷的完整對話。K=4，24 KiB 封包預算。路由、writer 與答案座標沿用原權重。','']
    for scope in SUBSETS:
        lines+=['## '+scope,'','|模型|方法|正確率 %|重聽率 %|平均 ms/題|','|---|---|---:|---:|---:|']
        for model in MODELS:
            for arm in ARMS:
                r=next(r for r in rows if (r['scope'],r['model'],r['arm'])==(scope,model,arm))
                lines.append(f"|{MODELS[model]}|{ARMS[arm]}|{r['accuracy']:.1f}|{r['audio']:.1f}|{r['ms']:.1f}|")
        lines+=['','還原＋路由的配對差與 95% 信賴區間','',
                '|模型|相對於|正確率差（百分點）|平均時間差（ms）|','|---|---|---:|---:|']
        for model in MODELS:
            for base in ('original','listen'):
                cells=[]
                for metric in ('acc','ms'):
                    r=next(r for r in contrasts if (r['scope'],r['model'],r['base'],r['metric'])==(scope,model,base,metric))
                    cells.append(f"{r['delta']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}]")
                lines.append('|'+ '|'.join([MODELS[model],ARMS[base],*cells])+'|')
        lines+=['']
    lines+=['## 指涉診斷','','僅限需要前文的位置。完整還原要求觸發改寫、推斷的事件及其有無極性皆與人工標記一致。','','|模型|指涉對象|觸發改寫 %|事件吻合 %|完整還原 %|','|---|---|---:|---:|---:|']
    for r in diagnostics:
        lines.append(f"|{MODELS[r['model']]}|{r['role']}|{r['coverage']:.1f}|{r['linked']:.1f}|{r['faithful']:.1f}|")
    lines+=['','## 估計與限制','','正確率與重聽率按題平均，涵蓋 seed 17、23、41。計時是 seed 17 的獨立實跑，含封包拆解、還原、路由，以及必要的 Opus 解碼、聲學處理與回答。同一場對話可重用該方法自己的聲學特徵。排除開場寫入、模型載入及磁碟 I/O。採共享單卡依序執行，輪換方法測量順序。區間用 20,000 次配對四元組重抽，連同各組錄音、回合、seed 和方法一起抽樣。時間只刻畫這次硬體負載。','','同一對話僅涉及兩個候選聲音。錄音來源相對本專案留出，無法確認模型預訓練是否看過。完整還原診斷依據程式回傳的事件和極性，未另外招募人員盲評語意。每個模型資料夾內的 scores.csv 含逐回合實際問句、還原文與答案，timing.csv 含計時。']
    ref_counts=Counter(t['role'] for c in clips for t in c['turns'] if t['context'])
    branched=sum(t['yes']!=t['no'] for c in clips for t in c['turns'])
    lines+=['',f"需要前文的回合中，{ref_counts['old']} 題指向開場事件，{ref_counts['new']} 題指向另一事件。{branched} 個位置會依上一答改變措辭。可獨立理解的控制題均引入第二事件，因此兩個子集的絕對難度不宜直接互比。",'','## 重現','','從專案根目錄執行 `bash final_event_k4/referent_route/run.sh`。單卡啟動器依序執行三個模型。摘要在 summary.json，context_turns.csv 單獨列出需要前文的逐題資料，matched_diagnostic.csv 另列固定直接重聽歷史後的結果（annotated 使用人工事件與極性做診斷）。']
    lines+=['','## 第一次聲學讀取發生在哪一輪','','下表統計 80 個可獨立理解的位置中，有多少次是在該方法該場對話第一次做聲學編碼（seed 17）。先前的指涉回合跳過聲學讀取時，首次解碼與聲學編碼的成本可能移到後面的明確問句。','','|模型|原路由|還原＋路由|直接重聽|','|---|---:|---:|---:|']
    for model in MODELS:
        tim=pd.read_csv(D/model/'timing.csv')
        counts=tim[tim.context==0].groupby('arm').encoded.sum()
        lines.append('|'+ '|'.join([MODELS[model],*[str(counts[a]) for a in ARMS]])+'|')
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('Verified all three models and wrote report.',flush=True)
if __name__=='__main__':tables()

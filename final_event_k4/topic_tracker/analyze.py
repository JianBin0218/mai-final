"""Paired source-group estimates, with unresolvable prompts retained for timing."""
import hashlib,json,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
from tracker import Tracker
import resolver as old
D=Path('final_event_k4/topic_tracker')
MODELS={'qwen':'Qwen2-Audio','dasheng':'MiDashengLM','voxtral':'Voxtral'}
ARMS={'original':'原還原器','tracker':'多話題還原器','listen':'直接重聽'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def select(f,section):
    if section=='all':return f
    if section=='explicit':return f[f.context==0]
    z=f[(f.context==1)&f.role.notna()]
    if section=='resolved_positions':return z
    if len(section)==1:return z[z.role=='ABCD'.index(section)]
    z=z[z.role==1]
    if section=='B_no_middle':return z[~z['query'].str.contains(r'\bmiddle\b',case=False,regex=True)]
    if section=='B_nonordinal':return z[~z['query'].str.contains(r'\b(?:middle|second|2nd|midpoint|central)\b',case=False,regex=True)]
    return z[z.kind==section]
def main():
    cs=read(D/'manifest.json');lock=read(D/'frozen.json')
    assert all(sha(Path(k))==v for k,v in lock.items())
    stamp=hashlib.sha256(json.dumps(lock,sort_keys=True).encode()).hexdigest()
    n=sum(len(c['turns']) for c in cs);groups=len({c['group'] for c in cs})
    frames=[]
    for m in MODELS:
        p=D/m; a=read(p/'audit.json')
        assert a['stamp']==stamp and all(sha(p/f)==h for f,h in a['hashes'].items())
        f=pd.read_csv(p/'scores.csv',dtype={'id':str}).assign(model=m)
        assert len(f)==n*9 and not f.duplicated(['id','turn','arm','seed']).any()
        assert set(f.id)=={c['id'] for c in cs} and f[f.seed==17].ms.notna().all()
        f['accuracy']=100*(f.answer==f.truth).astype(float).where(f.truth.notna())
        f['referent']=100*(f.label==f.target).astype(float).where((f.arm!='listen') & f.target.notna())
        neg=f['neg'].map({True:1,False:0,'True':1,'False':0})
        f['antecedent_turn']=100*(f.found_turn==f.intro_turn).astype(float).where((f.arm=='tracker') & f.target.notna())
        f['complete']=f.referent*((neg==f.gold_neg)&(f.rewrote==1)).astype(float).where(f.gold_neg.notna())
        f['reread']=100*(f.branch=='audio').astype(float)
        frames.append(f)
    f=pd.concat(frames,ignore_index=True)
    from language_audit import main as language_check
    language_check()
    script=pd.read_csv(D/'script_referents.csv')
    live=f[(f.context==1)&f.role.notna()&(f.arm!='listen')]
    checked=live.merge(script[['group','turn','original','tracker','antecedent']],on=['group','turn'],validate='many_to_one')
    assert len(checked)==len(live)
    assert (checked.referent==100*np.where(checked.arm=='original',checked.original,checked.tracker)).all()
    tracked=checked[checked.arm=='tracker']
    assert (tracked.antecedent_turn==100*tracked.antecedent).all()
    ix=np.random.default_rng(76241).integers(0,groups,(20000,groups))
    def boot(delta):
        z=delta.dropna().groupby(level='group').agg(['sum','count']).reindex(range(groups)).fillna(0)
        v=z['sum'].to_numpy()[ix].sum(1);c=z['count'].to_numpy()[ix].sum(1)
        if not np.any(c):return np.nan,np.nan,np.nan
        lo,hi=np.quantile(v[c>0]/c[c>0],[.025,.975])
        return delta.mean(),lo,hi
    rows=[];diff=[]
    scopes=['all','explicit','resolved_positions',*'ABCD','B_no_middle','B_nonordinal','anchor1','recent1','after1']
    for m in MODELS:
        for scope in scopes:
            z=select(f[f.model==m],scope)
            if not len(z):continue
            for arm,t in z.groupby('arm'):
                rows.append(dict(model=m,scope=scope,arm=arm,positions=len(t)//3,
                           scored=t.truth.notna().sum()//3,
                           **{k:t[k].mean() for k in ['referent','antecedent_turn','complete','accuracy','reread','ms','cpu_ms']}))
            for met in ('referent','complete','accuracy','reread','ms'):
                a=z.pivot(index=['group','id','turn','seed'],columns='arm',values=met)
                for b in ('original','listen'):
                    if met in ('referent','complete') and b=='listen':continue
                    val,lo,hi=boot(a.tracker-a[b])
                    diff.append(dict(model=m,scope=scope,metric=met,base=b,delta=val,lo=lo,hi=hi))
    r=pd.DataFrame(rows);v=pd.DataFrame(diff)
    r.to_csv(D/'by_topic.csv',index=False);v.to_csv(D/'contrasts.csv',index=False)
    f[(f.seed==17)&(f.context==1)].to_csv(D/'context_turns.csv',index=False)
    f[f.context==1].groupby(['model','size','role','arm'])[['referent','accuracy','reread','ms']].mean().to_csv(D/'by_topic_count.csv')
    f[(f.context==1)&(f.role==1)].groupby(['model','seed','arm'])[['referent','accuracy','reread']].mean().to_csv(D/'B_by_seed.csv')
    # Language-only test of a literal middle->second patch, replaying identical question/answer histories.
    keyword=[];byid={c['id']:c for c in cs}
    for cid,z in f[(f.model=='qwen') & (f.seed==17) & (f.arm=='original')].groupby('id'):
        c=byid[cid]
        h=read(D/'qwen/headers.json')[cid]['17']
        import struct
        positive=struct.unpack('<f',b'\0\0'+bytes.fromhex(h))[0]>0
        hist=[(c['writer'],positive)]
        state=Tracker();state.observe(*hist[0])
        for t in z.sort_values('turn').itertuples():
            q=t.query
            patch=lambda x:re.sub(r'\bmiddle\b','second',x,flags=re.I)
            _,p,*_=old.resolve([(patch(u),a) for u,a in hist],patch(q))
            _,_,pred,_,_,_=state.resolve(q)
            if t.context==1 and pd.notna(t.role):
                keyword.append(dict(group=c['group'],id=cid,role='ABCD'[int(t.role)],kind=t.kind,middle=bool(re.search(r'\bmiddle\b',q,re.I)),
                         original=int(t.label==t.target),patch=int(p==t.target),tracker=int(pred==t.target)))
            hist.append((q,t.answer));state.observe(q,t.answer)
    k=pd.DataFrame(keyword)
    k.groupby(['role','kind','middle'])[['original','patch','tracker']].agg(['mean','count']).to_csv(D/'keyword_control.csv')
    b=k[k.role=='B']; vals={w:100*b[w].mean() for w in ('original','patch','tracker')}
    base=f[(f.model=='qwen')&(f.arm=='listen')&(f.seed==17)]
    lines=['# 多話題追蹤的前瞻驗證','',f'{len(cs)} 段本專案留出的 FSD50K 自然錄音，{groups} 個來源與腳本組。{n} 個追問位置中 {int(base.truth.notna().sum())} 個可計答題準確率，{len(base[(base.context==1)&base.role.notna()])} 個可計依賴前文的指涉。三個模型、seed 17/23/41；各方法從相同的 K=4 首答座標、24 KiB 上限與相同的 Opus 位元組開始。獨立 Gemma 依提綱產生英文對話，全部文字在評測前由研究端判讀。沒有招募真人作者。','',
    '每次談到一個新聲音，追蹤器會保存引入順序、原問句與可辨認的事件名。另外按回合保存談話焦點和實際答案，用於解析回指、相對於另一話題的前後關係及回到舊主題。舊還原器、路由權重、聲學讀者都維持原版。直接重聽不輸出指涉判定。','',
    '## 需要前文的回合，依話題與模型','','每格採「指涉正確率 %／作答正確率 %／平均讀取 ms」。指涉要求選對事件；完整還原另要求輸出獨立問句並保留肯否。讀取含 CPU 判定與狀態更新、必要的聲學讀取，使用 seed 17 的獨立實跑。同一方法在自己的對話內可重用特徵。','',
    '|話題|指涉位置數|可計答題位置數|模型|原還原器|多話題還原器|直接重聽|','|---|---:|---:|---|---:|---:|---:|']
    for scope in 'ABCD':
        for m in MODELS:
            z=r[(r.scope==scope)&(r.model==m)].set_index('arm')
            cells=[]
            for a in ARMS:
                t=z.loc[a];ref='—' if a=='listen' else f'{t.referent:.1f}'
                cells.append(f'{ref}／{t.accuracy:.1f}／{t.ms:.1f}')
            lines.append('|'+ '|'.join([scope,str(int(z.iloc[0].positions)),str(int(z.iloc[0].scored)),MODELS[m],*cells])+'|')
    lines+=['','## 第二話題的配對比較','','新版減原版，95% 區間按整個來源組重抽 20,000 次，共用錄音、文字、seed 及方法一併抽樣。','','|模型|指涉差（百分點）|答題差（百分點）|讀取時間差（ms）|','|---|---:|---:|---:|']
    for m in MODELS:
        cells=[]
        for met in ['referent','accuracy','ms']:
            t=v.query("model==@m and scope=='B' and base=='original' and metric==@met").iloc[0]
            cells.append(f'{t.delta:+.1f} [{t.lo:+.1f}, {t.hi:+.1f}]')
        lines.append('|'+ '|'.join([MODELS[m],*cells])+'|')
    lines+=['','## 單詞替換對照','',f"固定 Qwen seed 17 原路由走過的對話，再把全文的 middle 換成 second，第二話題指涉準確率為 {vals['patch']:.1f}%；舊版 {vals['original']:.1f}%，追蹤器 {vals['tracker']:.1f}%。同一腳本重用於八段錄音，數字不代表獨立人類措辭的數量。",'',
    '直接重聽的每題聲學提示包含原始問題和該方法的對話歷史。每組錄音的每個事件各有四個出現、四個缺席；三事件組有完整八種組合，四事件組覆蓋每對事件的四種真值，聯合真值有相關。不同組使用不同來源與腳本，因此三事件與四事件結果屬分層描述。FSD 未標註按缺席處理。by_topic.csv 包括完整還原、重聽比例、CPU 時間、所有追問、明確問句、各話題及第二話題不含 middle／second 的子集。']
    lines+=['','## 全部追問的讀取成本','','追問含明確引入、依賴前文與語意無法評分的回合。表內依序為正確率（%）、重聽比例（%）、每題平均毫秒。','','|模型|原還原器|多話題還原器|直接重聽|','|---|---:|---:|---:|']
    for m in MODELS:
        z=r[(r.scope=='all')&(r.model==m)].set_index('arm')
        lines.append('|'+ '|'.join([MODELS[m],*[f'{z.loc[a,"accuracy"]:.1f}／{z.loc[a,"reread"]:.1f}／{z.loc[a,"ms"]:.1f}' for a in ARMS]])+'|')
    lines+=['','## 第二話題的問法','','下表固定 Qwen seed 17 舊方法的歷史，兩個還原器分析相同逐字問句與已答內容。每類列出獨立腳本組數，每組重用於八個不同音檔。','','|問法|回合數|腳本組數|原指涉 %|新指涉 %|','|---|---:|---:|---:|---:|']
    for key,title in [('recent1','上一輪剛介紹 B'),('anchor1','回到介紹 C 之前的話題'),('after1','重新參照開頭之後的話題')]:
        z=b[b.kind==key]
        if len(z):lines.append(f'|{title}|{len(z)}|{z.group.nunique()}|{100*z.original.mean():.1f}|{100*z.tracker.mean():.1f}|')
    for scope,title in [('B_no_middle','題目不含 middle'),('B_nonordinal','題目不含 middle、second、2nd、midpoint 或 central')]:
        z=select(f[(f.model=='qwen')&(f.seed==17)],scope)
        w=z.groupby('arm').referent.mean()
        lines.append(f'|{title}|{len(z)//3}|{z.group.nunique()}|{w["original"]:.1f}|{w["tracker"]:.1f}|')
    bs=script[script.role=='B']
    misses=bs[bs.tracker==0]
    lines+=['','## 引入回合與事件名稱','','第二話題共有 '+str(len(bs))+' 個可辨認的腳本位置。新版找對引入回合 '+str(int(bs.antecedent.sum()))+' 次，輸出正確事件類別 '+str(int(bs.tracker.sum()))+' 次。逐題核對涵蓋三個模型各自產生的全部作答歷史。']
    for (gold,guess),z in misses.groupby(['gold','tracker_output'],dropna=False):
        lines.append(f'有 {len(z)} 個位置的正確標籤是 {gold}，輸出為 {guess}。')
    lines+=['','一個純省略號的出題位置沿用同一出題模型在另一份腳本寫的同位置代詞問句。另有一個位置的兩個候選都殘留寫作占位指令，已在推論前移除。其餘有語意但指涉不明或限定時間的回合保留在對話歷史與耗時統計。能判定話題、無法從整段事件標籤判定答案的問句只計指涉及成本。完整答題與延遲見 by_topic.csv，腳本級逐題結果見 script_referents.csv。']
    bz=r[(r.scope=='B') & (r.arm=='tracker')]
    if (bz.reread==100).all():
        lines+=['','## 第二話題為何仍要重聽','','三個模型都對新版的第二話題追問執行了 100% 聲學讀取。封存的是第一題 A 的答案座標。還原器能找出 B 的原問句；凍結路由據此決定重聽，聲學 reader 收到當前原句和該方法自己先前的回答。路徑有相同的聲學讀取比例，先前回答仍可能不同，因此新版和直接重聽的最終正確率可以不同。']
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('Verified',len(f),'answers and',int(f.ms.notna().sum()),'timings.')
if __name__=='__main__':main()

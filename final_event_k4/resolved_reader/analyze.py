"""Paired comparison with the recording/script group as the resampling unit."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path('final_event_k4/resolved_reader')
PARENT = D.parent / 'topic_tracker'
MODELS = {'qwen':'Qwen2-Audio', 'dasheng':'MiDashengLM', 'voxtral':'Voxtral'}
SEEDS = (17, 23, 41)
INDEX = ['group', 'id', 'seed', 'turn']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checked_pairs(model, manifest):
    folder = D / model
    audit = json.loads((folder/'audit.json').read_text())
    assert sha(folder/'scores.csv') == audit['scores_sha256']
    assert all(sha(Path(k))==v for k,v in audit['inputs'].items())
    data = pd.read_csv(folder/'scores.csv', dtype={'id':str,'history_answers':str})
    assert data.ms.gt(0).all() and set(data.seed)==set(SEEDS)
    assert not data.duplicated(INDEX+['arm']).any()
    raw = data[data.arm=='verbatim'].set_index(INDEX).sort_index()
    resolved = data[data.arm=='resolved'].set_index(INDEX).sort_index()
    expected = {(c['group'],c['id'],seed,j) for c in manifest for seed in SEEDS for j in range(len(c['turns']))}
    assert set(raw.index)==set(resolved.index)==expected
    assert len(data)==audit['rows'] and len(raw)==audit['original_arm_reproduced']
    same = ['kind','query','standalone','role','truth','context','label','neg','branch','encoded']
    pd.testing.assert_frame_equal(raw[same],resolved[same])
    used = raw.branch.eq('audio')
    assert raw.loc[used,'acoustic_query'].equals(raw.loc[used,'query'])
    assert resolved.loc[used,'acoustic_query'].equals(resolved.loc[used,'standalone'])
    assert raw.loc[~used,'acoustic_query'].isna().all() and resolved.loc[~used,'acoustic_query'].isna().all()
    assert (raw.position+resolved.position==1).all()
    out = raw[same].copy()
    out['reread'] = used
    out['substituted'] = used & (raw['query']!=resolved.acoustic_query)
    out['same_history'] = raw.history_answers==resolved.history_answers
    out['verbatim'] = raw.answer
    out['resolved'] = resolved.answer
    out['matched'] = raw.matched_resolved
    out['raw_first'] = raw.position==0
    out['verbatim_ms'] = raw.ms
    out['resolved_ms'] = resolved.ms
    same_input = ~used | (out.same_history & ~out.substituted)
    assert (out.loc[same_input,'verbatim']==out.loc[same_input,'resolved']).all()
    b = out.context.eq(1) & out.role.eq(1)
    assert out.matched.notna().equals(b & used)
    for arm in ('verbatim','resolved','matched'):
        out[arm+'_accuracy'] = (out[arm]==out.truth).astype(float).mul(100).where(out.truth.notna() & out[arm].notna())
    return out.reset_index()


def interval(frame, metric, samples):
    stats = frame.groupby('group')[metric].agg(['sum','count']).reindex(range(samples.shape[1])).fillna(0)
    totals = stats['sum'].to_numpy()[samples].sum(1)
    counts = stats['count'].to_numpy()[samples].sum(1)
    if not counts.any():
        return np.nan,np.nan
    return np.quantile(totals[counts>0]/counts[counts>0],[.025,.975])


def measure(frame, samples):
    z = frame.copy()
    z['accuracy_delta'] = z.resolved_accuracy-z.verbatim_accuracy
    z['ms_delta'] = z.resolved_ms-z.verbatim_ms
    z['matched_delta'] = z.matched_accuracy-z.verbatim_accuracy
    unique = ['id','turn']
    out = dict(positions=len(z.drop_duplicates(unique)), scored=len(z[z.truth.notna()].drop_duplicates(unique)),
        group_count=z.group.nunique(), timed_pairs=len(z), scored_pairs=z.truth.notna().sum(),
        actual_substitutions=z.substituted.sum(), acoustic_reads=z.reread.sum(),
        reread_percent=100*z.reread.mean(), changed_percent=100*z.substituted.mean(),
        differing_histories=(~z.same_history).sum(), wrong_to_right=(z.accuracy_delta==100).sum(),
        right_to_wrong=(z.accuracy_delta==-100).sum())
    for col in ('verbatim_accuracy','resolved_accuracy','matched_accuracy','verbatim_ms','resolved_ms',
                'accuracy_delta','ms_delta','matched_delta'):
        out[col] = z[col].mean()
    for col in ('accuracy_delta','ms_delta','matched_delta'):
        out[col+'_lo'],out[col+'_hi'] = interval(z,col,samples)
    return out


def report(table, byseed):
    def get(model,scope):
        return table.loc[(model,scope)]
    def pair(r,m):
        return f'{r[m]:+.1f} [{r[m+"_lo"]:+.1f}, {r[m+"_hi"]:+.1f}]'
    lines = ['# 重聽時將追問還原成完整問題','',
        '同一批 136 段 FSD50K 錄音、17 組先前已用過的獨立模型撰寫對話、1,240 個追問位置。兩種方法均使用原封存的 K=4 首答座標及相同 Opus 音訊，路由和還原器均以先前版本執行。兩組在重聽時只替換目前這一句，歷史保留實際使用者原句及各組自己先前的答案。','',
        '## 第二個聲音，需前文的追問','',
        '每個模型有 328 個可辨認位置，其中 288 個可評答案。三個 seed 共 864 對可評答案、984 對實測時間。延遲為解包、追蹤、路由、必要的 Opus 解碼與聲學特徵計算、reader 作答及歷史更新的平均毫秒數。完整對話內可重用特徵；兩組及三個 seed 各自重新實跑。正差表示完整問題的數值較大。所有區間是 17 組腳本與配套錄音的配對 bootstrap 95% 區間。','',
        '|模型|原追問答對 %|完整問題答對 %|差異百分點 [95% CI]|原追問 ms|完整問題 ms|差異 ms [95% CI]|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m,name in MODELS.items():
        r=get(m,'B')
        lines.append(f'|{name}|{r.verbatim_accuracy:.1f}|{r.resolved_accuracy:.1f}|{pair(r,"accuracy_delta")}|{r.verbatim_ms:.1f}|{r.resolved_ms:.1f}|{pair(r,"ms_delta")}|')
    lines += ['', '## 凍結路由與相同歷史的核對','',
        '|模型|重聽次數／984|實際換句次數|錯轉對／對轉錯|固定原組歷史的答題差，百分點 [95% CI]|seed 17／23／41 各自的答題差，百分點|',
        '|---|---:|---:|---:|---:|---:|']
    for m,name in MODELS.items():
        r=get(m,'B')
        deltas='／'.join(f'{byseed.loc[(m,s),"accuracy_delta"]:+.1f}' for s in SEEDS)
        lines.append(f'|{name}|{int(r.acoustic_reads)}|{int(r.actual_substitutions)}|{int(r.wrong_to_right)}／{int(r.right_to_wrong)}|{pair(r,"matched_delta")}|{deltas}|')
    lines += ['', '兩組的逐題路由結果與還原文字全部相同。逐一重跑原追問組的答案，已與上輪 tracker 結果核對一致。固定歷史欄另取原追問組的歷史，在同一個 B 回合僅換掉最後問句，這個對照的額外推論未列入延遲。三個 seed 是同一批錄音的重複量測。','',
        '## 其他話題及全體追問','',
        '每格依序為原追問 → 完整問題的答對率 (%)、平均耗時 (ms)。全體含新話題引入與無法評分的追問，無法評分的回合只進入成本統計。','',
        '|範圍|指涉或追問位置／可評答案位置|Qwen2-Audio|MiDashengLM|Voxtral|','|---|---:|---:|---:|---:|']
    for scope in ('A','B','C','D','all'):
        r=get('qwen',scope)
        cells=[]
        for m in MODELS:
            t=get(m,scope)
            cells.append(f'{t.verbatim_accuracy:.1f}→{t.resolved_accuracy:.1f}% ‧ {t.verbatim_ms:.1f}→{t.resolved_ms:.1f} ms')
        lines.append('|'+ '|'.join([scope,f'{int(r.positions)}／{int(r.scored)}',*cells])+'|')
    lines+=['','## 回到第二個話題的方式','','每格是完整問題減原追問的答題差，單位為百分點，依實驗提綱的追問位置分層。','',
            '|問法|可計答題位置|Qwen2-Audio|MiDashengLM|Voxtral|','|---|---:|---:|---:|---:|']
    for key, title in [('recent1','緊接 B 的引入回合'),('anchor1','透過 C 找回先前話題'),('after1','重新詢問最初轉向的第二話題')]:
        scope='B_'+key
        cells=[f'{get(m,scope).accuracy_delta:+.1f}' for m in MODELS]
        lines.append('|'+ '|'.join([title,str(int(get('qwen',scope).scored)),*cells])+'|')
    lines+=['','三個模型依序在 cml30 的實體 GPU 5 上執行，工作站允許共用 GPU。兩個條件在每段錄音內交替先後順序；毫秒數用於同一輪內的配對比較。']
    lines+=['','[逐範圍統計及配對區間](by_scope.csv) · [第二話題按 seed](B_by_seed.csv) · [實驗設定](protocol.txt)',
            '', '從 repo 根目錄執行 `bash final_event_k4/resolved_reader/run.sh 5` 可依序執行三模型並重建統計。']
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    clips = json.loads((PARENT/'manifest.json').read_text())
    groups = {c['group'] for c in clips}
    assert groups==set(range(17))
    samples = np.random.default_rng(76241).integers(0,len(groups),(20000,len(groups)))
    rows, seeds = [], []
    for model in MODELS:
        pairs = checked_pairs(model,clips)
        context = pairs[pairs.context==1]
        scopes = {'all':pairs}
        for role, topic in enumerate('ABCD'):
            scopes[topic] = context[context.role==role]
        b = scopes['B']
        for kind,group in b.groupby('kind'):
            scopes['B_'+kind] = group
        for raw_first,group in b.groupby('raw_first'):
            scopes['B_verbatim_first' if raw_first else 'B_resolved_first'] = group
        for scope,group in scopes.items():
            rows.append(dict(model=model,scope=scope,**measure(group,samples)))
        for seed,group in b.groupby('seed'):
            seeds.append(dict(model=model,seed=seed,**measure(group,samples)))
    table = pd.DataFrame(rows).set_index(['model','scope'])
    byseed = pd.DataFrame(seeds).set_index(['model','seed'])
    table.to_csv(D/'by_scope.csv')
    byseed.to_csv(D/'B_by_seed.csv')
    report(table,byseed)
    print('Verified all 22,320 timed turns and the archived verbatim predictions.')


if __name__ == '__main__':
    main()

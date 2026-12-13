"""Render the verified external evaluation without embedding estimated results in prose."""
import csv,json
from pathlib import Path
D=Path('final_event_k4/context_transfer')
MODELS={'qwen':'Qwen2-Audio','dasheng':'MiDashengLM','voxtral':'Voxtral'}
ARMS={'raw_history':'原句＋歷史','full_history':'還原句＋歷史','raw_only':'只給原句','full_only':'只給還原句','always_raw_history':'每題重聽原句＋歷史','always_full_only':'每題重聽還原句','symbolic_full_only':'原生 Yes/No 快取＋還原句'}
def records(path):
    with path.open() as f:return list(csv.DictReader(f))
def main():
    s={(r['model'],r['scope'],r['arm']):r for r in records(D/'summary.csv')}
    v={(r['model'],r['scope'],r['arm'],r['base'],r['metric']):r for r in records(D/'contrasts.csv')}
    def n(x):return f'{float(x):.1f}'
    def ci(r,keys):
        a,b,c=[float(r[k]) for k in keys];return f'{a:+.1f} [{b:+.1f}, {c:+.1f}]'
    def diff(m,q,a,b,k='accuracy'):return ci(v[m,q,a,b,k],['delta','lo','hi'])
    lines=['# 在新的房間錄音中驗證重聽介面','',
       '120 個六秒片段取自 STARSS23 的 30 段來源錄音、16 個房間。每段來源的四個不重疊窗口涵蓋 A、B 有無的全部組合。音訊捐贈配對同來源、同 A 和 C 真值、相反 B 真值。主推論固定還原器、路由、K=4、24 KiB 上限與三個 writer seed。報表中的重聽率與準確率涵蓋 17、23、41；時間與反事實干預實測 seed 17。每個對話條件使用自己累積的回答。','',
       '## 第二個聲音的三次回訪','','每個模型、每種方法有 360 個位置、1,080 次作答。每格依序列答案正確率（%）、聲學讀取率（%）、平均每題讀取時間（ms）。','',
       '|回訪 B 的方法|Qwen2-Audio|MiDashengLM|Voxtral|','|---|---:|---:|---:|']
    def row(scope,arm):
        return '|'+ '|'.join([ARMS[arm],*['／'.join(n(s[m,scope,arm][k]) for k in ('accuracy','read_pct','ms')) for m in MODELS]])+'|'
    for arm in ARMS:lines.append(row('B',arm))
    lines+=['','## 成對差異','','單位為百分點。95% 區間對 16 個房間作 20,000 次 bootstrap；同一房間的片段、對話、方法和 seed 一起重抽。區間條件於選定的八種腳本。','',
        '|第二話題比較|Qwen2-Audio|MiDashengLM|Voxtral|','|---|---:|---:|---:|']
    for a,b,title in [('full_history','raw_history','保留歷史時改用還原句'),('full_only','full_history','已還原時拿掉歷史'),('full_only','raw_history','同時還原並拿掉歷史'),('raw_only','raw_history','拿掉歷史且保留原句'),('full_only','always_full_only','同一還原句，路由減每題重聽'),('full_only','symbolic_full_only','同一還原句，座標減原生 Yes/No 快取')]:
        lines.append('|'+ '|'.join([title,*[diff(m,'B',a,b) for m in MODELS]])+'|')
    lines+=['','## 答案是否跟著輸入證據改變','','換音訊降幅在保持問句、歷史和讀取決策固定時，用原音訊正確率減去換音訊後對原標籤的正確率。雙答正確率要求兩次都答對各自的真值。竄改前答效果是只把 B 首次明問的回答設為 Yes 與 No 時，相差多少百分點會答成 B 存在，已校正追問的肯否。只計 seed 17 實際選擇聲學讀取的 B 回合，額外干預不計入延遲。','',
        '|模型|條件|回合數|換音訊降幅 [95%]|雙答正確率 %|竄改前答效果 [95%]|','|---|---|---:|---:|---:|---:|']
    for m,name in MODELS.items():
        for a in ('raw_history','full_history','full_only','raw_only'):
            r=s[m,'B',a]
            prior=ci(r,['prior_effect','prior_effect_lo','prior_effect_hi']) if a.endswith('history') else '—'
            lines.append('|'+ '|'.join([name,ARMS[a],r['donors'],ci(r,['acoustic_drop','acoustic_drop_lo','acoustic_drop_hi']),n(r['both_correct']),prior])+'|')
    matched='B_same_other_classes'
    lines+=['','60 對聲音捐贈片段中，有 31 對的其餘 12 類事件在兩段內出現與否完全相同。其餘 29 對有一至三個其他類別也改變。限定前 31 對，依 Qwen、MiDashengLM、Voxtral 的順序，單給還原句時，換音訊的降幅（百分點及房間重抽 95% 區間）為 '+
            '、'.join(ci(s[m,matched,'full_only'],['acoustic_drop','acoustic_drop_lo','acoustic_drop_hi']) for m in MODELS)+'。即使標註類別完全配對，背景聲量、事件時長與時間位置也可能改變。']
    lines+=['','## 所有追問','','包含 A、B、C 與新話題引入，每種方法有 840 個位置。每格為正確率／聲學讀取率／平均 ms。','',
            '|方法|Qwen2-Audio|MiDashengLM|Voxtral|','|---|---:|---:|---:|']
    for a in ARMS:lines.append(row('all',a))
    lines+=['','八種對話框架由獨立 Gemma 依提綱產生，以事件名取代佔位字，研究端在推論前選句。部分問法跨腳本重用；在第三話題回訪加上「I asked about」以界定談話順序。STARSS23 是新於本專案的錄音，模型預訓練接觸狀況未知。來源片段除 B 外仍可有其他聲學差異。毫秒數只適合同一模型同輪比較，寫入成本與模型載入不計。','',
            '[每話題 Yes/No 快取補充比較](TOPIC_CACHE.md) · [各話題、問法與 seed](summary.csv) · [完整配對差異](contrasts.csv) · [重現與來源](README.md) · [原始協定](protocol.txt)']
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()

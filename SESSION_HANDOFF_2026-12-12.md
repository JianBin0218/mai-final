# 音訊記憶 final project 交接｜2026-12-13 更新

## 正式主線與現況

**四個向量保存的判斷會跟著正確的聲音走嗎？** 最新主實驗改變訓練時哪一份記憶交給哪一道正確的讀取題目，然後在新聲源測試未編輯的記憶。原先的同錄音投影交換是第二個問題，檢查哪部分記憶能影響兩個回答。

直接進入 cml30 既有 worktree `/tmp2/b12902071/codex/state/worktrees/audio-memory-paper/mai-final`，分支 `study/query-transfer-paper`，GitHub 同名分支收錄論文、海報、程式與 CPU 重現所需的封存結果。登入位置 `/tmp2/b12902071/m_final` 的交接檔連到這份文件，該位置的研究目錄較舊。請保留此 worktree 的音訊、基礎模型與完整向量快取，這些資料留在本機。

### 結案入口

- [14 頁英文主稿與附錄](final_event_k4/paper/study/study.pdf) · [論文 TeX](final_event_k4/paper/study/study.tex) · [直式 A0 海報](final_event_k4/paper/study/poster.pdf) · [海報 TeX](final_event_k4/paper/study/poster.tex)
- [逐題互動頁](final_event_k4/paper/study/explorer.html) · [中文口試與展示腳本](final_event_k4/paper/study/PRESENTATION.md) · [中文結果摘要](final_event_k4/coupling/README.md) · [貢獻與相關文獻](final_event_k4/coupling/POSITIONING.md)
- [封存包重建指令](README.md#recreate-the-course-zip) · [封存驗證](final_event_k4/paper/study/release.json) · [重現指引](final_event_k4/paper/study/REPLAY.md) · [原始計畫](final_event_k4/coupling/PROTOCOL.md) · [資料字典](final_event_k4/coupling/DATA.md) · [結果表](final_event_k4/coupling/results.csv)
- 課程規格見本機的 `mai26_fp.pdf`。海報繳交 12/23，現場展示 12/24，報告與程式碼繳交 12/30。課程未指定海報尺寸，這一版採 A0 直式。作者按使用者回覆保留 `Multimodal AI Final Project`，兩份文件共用 [identity.tex](final_event_k4/paper/study/identity.tex)。GitHub 上的研究版本與課程繳交分開處理，目前尚未代為繳交。

### 設計、結論與限制

1. **主要判定通過。** 各模型五種訓練條件、六個配對種子，共 60 份新權重。在 FSD50K 的 64 組互不共用聲源的先後混音上，100 × S 從 Agree 到 Oppose 分別為 Qwen2-Audio +65.5 至 −59.6、MiDashengLM +66.6 至 −39.9。四個方向區間全過關，連種子一起重抽也成立。S 是四個答案完整跟隨寫入正解的比例，減去完整反向的比例。兩種情形都只答對一半。
2. **改善判定未通過。** Balanced 使 S 接近零，對新問題的成對正確率相對 Matched 分別改變 +12.1 和 +0.5 個百分點，原題卻下降 55.8 和 59.6 個百分點。不能宣稱已修復可重複使用的記憶。相關結論和失敗都在[兩模型共同判定](final_event_k4/coupling/primary.json)。
3. **舊權重干預在新錄音重現。** 三個舊種子各用自己的方向，兩題按指定方向一起翻轉的比例，相對等距正交移動高出 68.6 和 61.6 個百分點。但拿舊方向平均後套到新權重，無法解釋反轉。固定名詞改成否定問法也無法唯一判定投影語意。
4. **真實錄音的窄範圍支持。** 128 段未重新混音的 DESED 影片錄音只問一題「有沒有人說話」。有標註與替代事件寫入造成的答是率差，分別從 +69.3 至 −64.3 和 +66.9 至 −16.5 個百分點。這批資料不加入 S，不能當作雙題或自由對話驗證。
5. **重聽路由已獨立結案。** [186 題 CPU 交叉驗證](final_event_k4/evidence_scope/gain_route/README.md)按錄音切分，每模型讀 149 題，相對現行路由為 +1、+3、−4 題。因此沒有擴大路由錄音。這項開發證據與新的記憶訓練研究使用不同的問題和資料。

### 操作與驗證

本輪 60 份訓練、每模型 640 段受控波形、128 段自然錄音及 CPU 重算都完成。七次模型程序逐一執行，包含一次收到 SIGTERM 的 Qwen 訓練。核對保留的 17 份完整結果後，只重跑中途那一份，再繼續原佇列。單卡鎖、實體 GPU、PID、退出碼與時間詳見[執行紀錄](final_event_k4/coupling/RUN_LOG.md)及[機器可讀紀錄](final_event_k4/coupling/execution.json)。最後一個 GPU 程序於台灣時間 12/13 14:38:51 正常退出。本次沒有待接手的研究作業或排程。

在 worktree 根目錄執行 `bash final_event_k4/paper/study/build.sh replay` 即可從分數重建主稿、海報和互動頁。只重算數字可用 `cpu`，重查本機音訊與完整向量用 `source`。重做 GPU 研究時請用 [prepare_run.py](final_event_k4/coupling/prepare_run.py) 另建輸入目錄，保留已完成的研究。沿用共享帳號最多一張實體 GPU、CPU 0–3、單執行緒數值函式庫、程序完成事件喚醒與觀察逾時先確認原程序的規範。程式與資料放在 /tmp2 或 /tmp3。

本機正式封存包為 `final_event_k4/paper/study/audio-memory-study.zip`。從 GitHub 下載的原始版本可在重建 PDF 前使用 `python3 final_event_k4/paper/study/restore_archive.py` 產生並驗證同一份封存包。ZIP 的 SHA-256 為 `a1fb3a55f50615d1b7583d4aaddd328ecb3684d84f8dd7287a7a4135c1fcc11f`。從空目錄重新解壓，僅使用 Python 3.10、NumPy 2.2.6 及排版工具，驗證 39 個重建檔案逐位元相同，主稿與海報所有頁面逐頁轉圖相同。另一次同輸入打包的 ZIP 也逐位元相同。另在獨立解壓副本接回本機音訊與完整記憶，執行 [完整資料重播](final_event_k4/paper/study/source-replay.json)，43 個重建檔案和兩份 PDF 都與封存版本相符。包內含分數與寫入權重，原音訊、基礎模型和完整向量快取另外保存。主實驗和範圍已收斂，沒有待補的預定試驗。

<details>
<summary>2026-12-12 採用時的交接紀錄，舊稿與當時的下一步</summary>

## 現行主線 · 2026-12-12 正式採用

**四向量音訊記憶中的判斷，是否仍與它描述的聲音綁定？** 專案以同一錄音、回答前的記憶干預為核心。論文、海報與後續研究沿用這一問題。

請直接進入 cml30 既有 worktree `/tmp2/b12902071/codex/state/worktrees/audio-memory-paper/mai-final`，分支 `study/query-transfer-paper`，採用時 HEAD 為 `aab91ab`。最新論文與結果含未提交檔案，請保留本機狀態。登入目錄的交接檔連到此檔，但那裡的研究目錄是舊版。下列連結已改為相對於專案根目錄的路徑。

- [正式主稿，8 頁 PDF](final_event_k4/paper/binding/binding.pdf) · [LaTeX](final_event_k4/paper/binding/binding.tex) · [CPU 重播封存包](final_event_k4/paper/binding/binding-replay.zip)
- [研究摘要、結果與機制界線](final_event_k4/answer_binding/README.md) · [計分前固定的方案](final_event_k4/answer_binding/PROTOCOL.md) · [探索性分析紀錄](final_event_k4/answer_binding/MARGINS.md)
- 課程規格見本機的 `mai26_fp.pdf`。課程規格和研究任務分開處理。海報繳交 12/23，現場展示 12/24，報告與程式碼繳交 12/30。

## 已完成與下一步

1. **主結果已完成。** 固定錄音，交換單一投影。對另一組互斥聲源，兩題都按指定方向翻轉的比例相對等長正交對照，在 ESC-50 提高 82.0、80.6 個百分點，在 UrbanSound8K 提高 51.0、31.2 個百分點，順序為 Qwen2-Audio、MiDashengLM。在 worktree 根目錄執行 `bash final_event_k4/paper/binding/build.sh replay` 可用 CPU 重建新版。先前的跨錄音稿保留為支撐證據。
2. **優先釐清投影代表什麼。** 先看主稿表 6 的極性對照，區分聲音是否存在、問題的正確答案與模型選擇的回答形式。現有結果無法唯一判定三者。新比較應先說明哪些結果能區分解釋，再決定是否需要推論。兩批混音均已用於先前研究，沒有全新來源的驗證。
3. **重聽路由已結案。** [186 題按錄音切分的 CPU 比較](final_event_k4/evidence_scope/gain_route/README.md)在每個 reader 重聽 149 題時，Qwen、MiDashengLM、Voxtral 相對現行路由的答對題數差分別為 +1、+3、−4。平均差為 0.00 個百分點。未擴大收集路由驗證錄音。自然對話、壓縮成本與早期 A／B／C 實驗保留為研究沿革。

### 下一項比較的判讀方式（研究構想，尚未執行）

固定錄音與聲音名稱，在寫入端和讀取端分開改變問句極性。先確認完整音訊下兩種問法都能辨識，再判讀干預方向。既有缺席問法只有 MiDashengLM 通過，Qwen 的結果保留為能力限制。

| 候選解釋 | 在相同錄音下可區分的預測 |
|---|---|
| 聲音是否在場 | 寫入問題從「存在」改成「缺席」時，投影仍追蹤同一個聲音的在場狀態。 |
| 寫入命題的真值 | 同一聲音的寫入問題取反時，投影判定也應取反。 |
| 讀取時重複回答 | 只把讀取問題取反時，若只是重複「是」或「否」，干預對回答的影響方向應維持。另需交換選項位置，排除只偏好某個字母。 |

寫入與讀取可能各自符合不同預測。若方向隨模板不穩，保留「兩個回答受同一投影影響」的行為結論。

## 工作站與長作業

遵循 cml30 登入公告及使用者的單卡要求。程式與資料放在 /tmp2 或 /tmp3。沿用既有 CPU 配置 `taskset -c 0-3 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` 與 worktree 的 `.venv/bin/python`。GPU 可與他人共用。共用帳號同時最多使用一張實體 GPU，同卡顯存足夠才併跑。本次綁定研究依序使用實體 GPU 0，兩模型皆已退出。後續依當時帳號佔用與顯存選卡。參考[單卡鎖與程序回收](final_event_k4/evidence_scope/reuse_reader/launch.py)及[完成事件依賴](final_event_k4/evidence_scope/after_job.py)。長作業記錄實體卡、PID、退出碼，依完成事件喚醒；觀察逾時時先確認原程序，避免重複啟動。

</details>

<details>
<summary>歷史交接原案 · 186 題分析已完成，以下為當時規劃</summary>

本機是 cml30。請在現有 worktree `/tmp2/b12902071/codex/state/worktrees/audio-memory-paper/mai-final` 工作。分支是 `study/query-transfer-paper`，交接時 HEAD 是 `aab91ab`。最新論文、自然對話資料和多個腳本仍是本機未提交的工作，GitHub 上的 HEAD 無法重建當前工作狀態。登入目錄 `/tmp2/b12902071/m_final` 另有較早的檔案與快取。舊的 `PROJECT_HANDOFF.md` 提供研究沿革，本輪從下面的留出驗證與 CPU 分析接續。

- [14 頁論文（含附錄）](final_event_k4/paper/dialogue_memory.pdf) 與 [LaTeX 主檔](final_event_k4/paper/dialogue_memory.tex)
- [自然對話實驗索引、25 個證據連結與重算指令](final_event_k4/evidence_scope/README.md)
- [等預算隨機對照與上限](final_event_k4/evidence_scope/waveform_control/budget_full.json)、[逐題成對回答評分](final_event_k4/evidence_scope/waveform_control/report.json)、[依錄音配對的時間與準確率差](final_event_k4/evidence_scope/waveform_control/paired_budget.json)

上一輪目標已完成，交接時沒有本研究的 `evidence-*` tmux 作業。新一輪只完成規劃，尚未訓練收益路由、建立新測試集或排 GPU。使用者要繼續主研究線，希望重視可泛化性、方法貢獻與能推翻結論的比較。

## 支撐下一輪的發現

K=4 記憶可保留可編輯的第一題答案。控制式對話裡，把指涉改寫成完整問題，有時能恢復第二事件辨識。自然對話中，辨認話題、判斷前文是否足夠，以及讀對新聲學證據，是三個分別評量的能力。

| 既有資料 | 交接時的結論 |
|---|---|
| 186 個 AVSD 人類聲音追問，各來自不同錄音 | 每模型重聽 153 次時，凍結路由搭配原生純文字回答的完整答對數為 Qwen 102、MiDashengLM 83、Voxtral 72。同配額分層隨機的期望分別為 102.1、83.1、70.6，事後最佳分配為 115、92、84。這個上限使用答案得分，只用來衡量改善空間。 |
| 80 段來源獨立的既有驗證錄音 | 凍結路由只在 15 題沿用答案。相對原快取，兩個模型評分者都判定完整前文對 Qwen 與 Voxtral 沒有改善，但對 MiDashengLM 的判定方向相反。這批結果已看過。 |
| 21 個有三個以上聲音話題的人類對話 | 檢查引用把指涉命中從 4/15 提到 11/15，但七次略過重聽中，只有兩次符合事前標註的可沿用條件；另有五次需要新證據。只有四段前文明確肯定至少三個聲音曾出現。 |
| 26 個 ICSI 自然澄清請求 | 實際後續回覆的自動逐字稿答對 13/26，先前回合 1/26，凍結路由 3/26。此處觀察的是人與人已發生的回覆。 |

## 下一輪第一個可交付結果

研究問題是「在讀音訊之前，能否預測這個 reader 重聽該題，相對只看完整前文會不會改善？」第一步在 CPU 使用 186 題的封存輸出。這批資料從此是新方法的開發集。保留既有 14 頁論文作為上一輪成果。

1. 從 [read_budget.py](final_event_k4/evidence_scope/waveform_control/read_budget.py) 沿用驗章和逐題 join。每段錄音、每個 reader 一列，應有 186 × 3 列。用 aligned 與 text 的 full-credit 差定義 +1、0、−1。先核對改善／變差筆數應為 Qwen 24/13、MiDashengLM 2/13、Voxtral 20/15。
2. 按錄音做交叉驗證，同錄音三模型必須留在同一折。依次比較只看問法、問法加前文、再加 reader 身分。只用決策時可見的特徵；兩分支回答、人工或模型事後標註、音訊及測試得分均不作為事前輸入。門檻與超參數只用訓練折選。保留每折預測與來源 ID。
3. 交付每模型的折外配對表：同配額分層隨機、現行路由、收益預測路由、事後上限。第一張表用歷史配額 153/186 作可比性檢查；另列規劃中的 80% 主預算，以及 25%、50%、全重聽曲線。明訂整數配額與同分處理。列完整答對數、重聽次數、錄音層級不確定區間與路由成本，保留路由使答案變差的案例。離線固定配額排名和逐題上線門檻分開報。
4. 依折外收益與兩分支得分不同的頻率，估正式樣本量並凍結方法。正式驗證改用未參與本專案調整的新錄音與原始人類追問；核對 [來源與 PCM 排除紀錄](final_event_k4/evidence_scope/human_multitopic/holdout.json)。三模型各跑同題純文字與音訊分支，固定回答器與讀取配額，再對照既有路由、每話題快取、分層隨機、全重聽與純文字。額外做跨 reader 留一驗證、事前抽樣的替換錄音對照與盲聽評分。真人盲聽仍待安排；既有第二份評分是模型評分。
5. 成敗看新錄音的等預算優勢、跨 reader 轉移與實際成本。若只能在已見的 186 題取得優勢，就記錄限制。低成本聲學預覽是後續候選，先用 CPU 結果決定是否值得投入。

</details>

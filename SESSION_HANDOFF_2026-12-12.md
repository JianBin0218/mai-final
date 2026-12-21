# 音訊記憶 final project 交接｜2026-12-22 台北時間

## 最新作品

沿用 cml30 的既有 worktree `/tmp2/b12902071/codex/state/worktrees/audio-memory-paper/mai-final`，分支 [study/question-conditioned-four](https://github.com/JianBin0218/mai-final/tree/study/question-conditioned-four)。登入位置的交接檔連到這裡。保留未提交檔、音檔、訓練快取和另一個 session 的 `final_event_k4/coupling/LEARNING.md`。署名沿用 Multimodal AI Final Project。

[新版論文](final_event_k4/paper/four/report.pdf) · [A0 直式海報](final_event_k4/paper/four/poster.pdf) · [中英講稿](final_event_k4/paper/four/speaker.html) · [互動展示](final_event_k4/paper/four/four.html) · [摘要與展示說明](final_event_k4/paper/four/README.md) · [數據和單檔介面](final_event_k4/four_query/README.md) · [封裝與核對紀錄](final_event_k4/paper/four/release.json)

[前一版](final_event_k4/paper/submission/report.pdf)已合併至 [main](https://github.com/JianBin0218/mai-final/commit/c19222851a58ea2c29b5817a9cb6d7f83f7b2633)，也保留 `release/audio-memory-course-v1`。兩版都是 8 頁正文、2 頁參考文獻、7 頁附錄。研究分支是後續加強版，尚未合併至 main，未代交課程。沿用 GitHub 的四個歷史分數封存檔和 `restore_scores.py`。本機舊資料採直接展開儲存，兩邊歷史提交雜湊不同。同步時保留遠端既有封存檔，並逐項核對新增檔案。

## 12 月 22 日，回應最新複審

最新研究的問題是，把同樣的訓練機會交給首題寫入器，並且真的讓它練習換題，是否還需要在問題出現前寫好四個向量？先讀新版正文第 1、4、6–8 頁。[中文解讀](final_event_k4/paper/four/README.md)和[逐項結果](final_event_k4/four_query/mix_study.md)有完整判準。第 13 頁是開發集選模，第 12 頁是新定理。舊稿與舊判定另留在歷史版本。

### 哪些選擇在何時決定

- 12 月 21 日 06:06、06:08 先在本機固定主計畫、訓練順序與初始狀態，06:08:52 啟動第一批。只有寫入時的題目隨配方改變。七種訓練換題比例為 0、1/16、2/16、4/16、8/16、12/16、16/16。0 沿用 Matched+ 的六個權重。[公開程式和計畫](https://github.com/JianBin0218/mai-final/commit/3c2fb40754bc4701ccfa902d5cfa64a58be4d0b5)整批在開發訓練期間上傳。額外計數的證明與固定混用上界也在這一階段加入。
- 用種子 17 的 32 組開發集，要求原題 M 至少為 0% 配方的 M 減五點，再最大化換題 P。前五個 Qwen 開發結果出來後才[設計三個補充比例](https://github.com/JianBin0218/mai-final/commit/c87c6498f51a99709aa8befc121cbc389af860fd)。[七點的選擇](https://github.com/JianBin0218/mai-final/commit/8e077573ae0234b30bbb3c85a832474d52aafa5b)為 25% 和 0%，加密到十點後不變。另有事前指定的最大化 min(M,P)，選出 50% 和 100%。
- [同架構不給題目](https://github.com/JianBin0218/mai-final/commit/eaa1572b1cf8a6bd7ff03bcf90712e922e186cdc)是看過開發結果及部分訓練軌跡後的次要分析。每個模型 36 次主實驗、3 次補查、6 次 Blind+，共 90 次新訓練。[五個非開發種子的權重](https://github.com/JianBin0218/mai-final/commit/9c7eec0cde9edfa98c7437fd42610c6e746ae846)、[測試封存](https://github.com/JianBin0218/mai-final/commit/29256ea97e2de30d64910b980e41c9634b7656ab)與[最後補充封存](https://github.com/JianBin0218/mai-final/commit/5a6d869d61138ba5854629a280ff4241418fd746)都早於新錄音推論。
- 兩模型共用 48 組新聲源，192 個不同來源、192 位上傳者、24 個熟悉名稱。43 位上傳者曾出現在上輪 40 組，前 32 組不含這項重疊。只有三位完全未出現在整個計畫的清單。用同一批錄音做兩種比較，不能當成 96 組。

### 哪些結論可以說

1. **改寫入提示。** 原來的六個 Cued 擬合在 48 組上的總增益為 +34.85 和 +5.18 點，排除完整跟隨及反轉的貢獻 +27.59 [21.92, 33.68]、+5.13 [2.27, 8.25]，同答部分 +18.62 [14.43, 23.11]、+1.19 [−0.72, 3.52]。延續 40 組的判定。MiDashengLM 在新一批拿掉任一個種子或名稱等權都仍通過第二項。只看同答則仍僅 Qwen 明確。
2. **從摘要能知道什麼。** d 為兩個首題同答又都沒答對整對的次數占全部試次的比例。只知 M、P、S、d 時，同答貢獻 J 的下限為 max(−P, M+d−1)，上限為 min(d,M,1+M−2P−d)。[證明與反例](final_event_k4/four_query/mix_extension.md)及[4,096 種枚舉](final_event_k4/four_query/mix_theory.py)已核對。Qwen 40、48 組的樣本下界為 +5.65、+0.74 點，重抽區間都含零。直接估 J 的區間不含零。
3. **等量練習換題。** 每次 10,752 題次與 448 次更新。五個未參與選模的種子做主比較。Qwen 25% 對 0% 的 P +2.21、M −7.42 點，MiDashengLM 保留 0%。兩個選出的配方都沒同時改善換題並保留原題。Fixed 在兩模型的成對正確率 72.24% 和 72.86%，對選定配方換題 +63.28 和 +66.29 點，通過兩模型三項判準。但對 0% 的 Qwen 原題是 −1.61 [−5.73, 2.58] 點，仍未通過 −5 點。不能把它寫成保住所有基線。
4. **可行解法的邊界。** [七種配方的事前固定混用](final_event_k4/four_query/mix_frontier.md)若要保留原題，換題對 Fixed 落後的下限為 43.60 和 59.68 點。這不涵蓋逐題路由或其他訓練法。[同一語言模型寫入器](final_event_k4/four_query/mix_blind_results.md)在使用時直接拿掉題目只有 4.32% 和 8.15%，訓練時也拿掉可達 63.31% 和 20.36%。部分全換題擬合在第二輪仍接近猜測，不能宣稱架構不可能學會。
5. **使用時多常換題。** [事後用途分析](final_event_k4/four_query/mix_use.md)是在看過 Qwen 的測試結果後加入。成對計分時，從 9% 和 0% 起，20,000 次重抽中至少 19,500 次一路到 100% 都勝過七種配方。單題為 9% 和 1%。不當作實際換題率、部署保證或新的原題保留條件。
6. **自然錄音。** 在曾用過的 100 段、20 段分別測轉移，無新增確認樣本。Qwen 的 25% 在 100 段換題 +5.80 [−0.53, 13.54] 點。舊的 Lab、Diff 及六次、十次、三十次檢驗均保留，見下方。

[兩模型完整分數與重算](https://github.com/JianBin0218/mai-final/commit/4abd3122c5ceb1a8f468c825e265516c755c2e28)涵蓋 741,888 筆新增 A/B 決策。90 次新訓練共 967,680 次題目曝光、40,320 次更新，訓練計時合計 15.77 小時，未計入前處理、模型載入、開發評分、訓練間隔及測試推論。依共用帳號單卡鎖執行。CPU 核對了 192 份記憶分檔，共 95,040 筆記憶。分檔留在本機，公開重算採用兩選項分數。

## 12 月 21 日，回應複審的三項研究工作

研究問題是只換寫入提示能救回多少答案，以及那部分損失能否由首題正解的方向解釋。先看正文第 4、6–8 頁和附錄 B、C、E、G。[逐項數值與限制](final_event_k4/four_query/review_study.md)可由 CPU 從封存的選項分數完整重建。歷史六次自然錄音、十次雙模型驗證、三十次單模型穩定性檢查要分開說。

### 把首題寫入器補到相同訓練量

[事前設計](https://github.com/JianBin0218/mai-final/commit/1485a6971b0f86f1cdfa31b4de1e65b770c5b5c8) · [測試前封存](https://github.com/JianBin0218/mai-final/commit/7ec96803d34c5c84bab7129b572cf068a1128df5) · [分數](https://github.com/JianBin0218/mai-final/commit/a3fc44afc9cae874e5fc4209dcc4ebb52abd2828)

原本的 Matched 只用 192 段混音。Matched+、Cued 和 Fixed 使用相同的 1,344 段混音、10,752 次題目曝光、24 題批次、448 次更新與選項配置。模型結構、運算量、參數量及最佳化器仍有差異。另比較各方法自行從八個設定選出的版本。這次鎖定 40 組新聲源，160 位上傳者和 18 種訓練用過的名稱。Fixed 相對 Matched+ 的換題增益為 +61.04 和 +62.51 點。原題差異為 −2.21 [−6.95, +2.19] 和 +5.16 [+0.03, +10.68] 點。Qwen 無法排除超過 5 點的損失。兩模型都通過對舊 Matched 和兩種 Cued 的測試。

### 方向與提示錯配的可辨識範圍

固定同一模型、權重、讀取題、錄音對與選項。只把寫入時看到的兩個首題換成當前題。比對兩個正解相反的首題時，每段都同答的子集合以全體試次為分母，貢獻記為 J。只知道原題 M、換題 P 和方向 S，J 的可達下界為 max(−P, M−1)，永遠不大於零。推導及[驗算程式](final_event_k4/four_query/review_region.py)也給出上界、全部九個頂點及可行構造。這是觀察到的二元決定所能識別的範圍。

80 組舊資料提出假設。40 組新資料的 Cued 在兩模型總增益為 +34.93 和 +3.74 點，排除任一錄音有完整跟隨或反轉後的全體貢獻為 +28.88 [23.55, 34.21] 和 +3.23 [0.20, 6.07] 點。兩模型達原訂標準，但略去調參種子 17 後 MiDashengLM 下限為 −0.23。更強的 J 結果是 +20.89 [16.28, 25.70] 與 −0.13 [−2.60, +2.16]，只支持 Qwen。這些實驗無法由回答唯一確定內部機制。

### 自然錄音和訓練穩定性

[十次驗證封存](https://github.com/JianBin0218/mai-final/commit/affb6f40499edde427fe70bdcf9611fd829b0ce5) · [結果](https://github.com/JianBin0218/mai-final/commit/026cccdf90b773e75d4add5e6ebd90173df796da) · [同一批檔案更換讀取裝置](https://github.com/JianBin0218/mai-final/commit/60872bd799801aa6f074aa6b955cf3cfd13a4b49)

原始六次同號種子配對下 Lab 兩模型達標。完整 bootstrap 分布中，Qwen 在 720 種配法中有 296 種能保住原題。主驗證在原 100 段，各方法各另訓練十次，保留一次 Qwen 訓練失敗（2015）。重抽 50 個完整交換對和獨立訓練各 100,000 次，Wide 與自己的 Lab 共同抽樣。相對原始 Matched，Lab 的原題差異為 +0.59 [−13.84, +10.69] 與 +25.16 [17.08, 33.36] 點。只有 MiDashengLM 通過。另 20 段不平衡錄音兩模型都沒通過。Blackwell 改到 A6000 重讀 112,000 個決策後，五項門檻及額外對照的判定都不變。

[30 次追加計畫](https://github.com/JianBin0218/mai-final/commit/660e748127f4a8f10f7265c616d6648e68c81784) · [執行前程式與種子](https://github.com/JianBin0218/mai-final/commit/d90f9faad55fa554097b120bcac8289fb73d157f) · [90 份權重和警示](https://github.com/JianBin0218/mai-final/commit/ac3cacd5439f098f654f17aa371cdf2137de24c8) · [已核對結果](https://github.com/JianBin0218/mai-final/commit/f3ef8e154c6deed4be15293f31a2f2e558a5508a) · [逐次紀錄](final_event_k4/four_query/stability_results.md)

看到十次結果才設計這一批。Qwen 各另 30 次，Matched 0/30、Fixed 1/30 觸發第二輪單題正確率不超過 50% 的警示（4124）。不移除失敗訓練，Lab 在原 100 段相對 Matched 原題 +4.01 [−3.05, +10.65] 點，另 20 段 +6.94 [−1.39, +16.53] 點。Qwen 兩批都通過五項條件。未新增錄音或重驗 MiDashengLM，不能據此改寫原先的雙模型結論。若只允許一次額外重訓，原 100 段的改變為 +2.06 [0, +6.03] 點。870 種有序選擇相依，區間按 30 次訓練重抽。重訓的效益仍不確定。

實驗全程遵守共用帳號單卡鎖。十次驗證的 Qwen 1010 訓練曾中斷，確認程序退出後從原種子重跑。同一批資料的硬體重讀收到兩次 SIGTERM，核對已完成檔案後續跑。追加 30 次完整訓練、寫入和讀取各自正常結束。沒有保留等待中的實驗或排程。

## 12 月 20 日，原始六次自然錄音實驗

以下至「本機交付檔」前為歷史進度，頁碼、數量及當時判定僅適用各自版本。新版自然錄音主表為表 4，擴充結果在表 14–16。

[測試前的封存](https://github.com/JianBin0218/mai-final/commit/e9baab822faeae7668c9ab47de37112585ceb367) · [測試分數](https://github.com/JianBin0218/mai-final/commit/f3f434123dd3aee15c5a71c2f20cb4ce2e52b7dd) · [研究與重算方式](final_event_k4/four_query/natural_study.md) · [完整判定](final_event_k4/four_query/evidence/natural/results.json)

論文第 8 頁表 3 和第 17 頁表 13 已更新。先前 80 段 Clotho-AQA 改作開發，另取 472 段適應訓練，100 段做保留測試。三組的錄音及已知上傳者互斥。測試是公開 train 與 validation 標註上的內部切分，沒有使用官方 test 作本輪推論。400 個測試問題中，89 個跟訓練或開發文字相同。51 位測試上傳者有其他作品曾列入較早評估。只保留區隔最嚴格的 24 對錄音也有報告。

- **主要假設沒有跨模型成立。** 每個 reader 用 7,552 次完整音訊分數，固定問題、換錄音，訓練四向量寫入器。依開發集選定的 Diff 在 Qwen2-Audio 為 57.00%，低於原本 Wide 60.27%。MiDashengLM 為 77.38%，比 Wide 73.25% 多 4.13 點，95% 區間為 [0.19, 8.21]。這台模型相對簡易方法 Spread 的優勢不確定，且限制到 24 對後，相對 Wide 的區間也跨零。
- **另列的人工答案訓練能在兩個 reader 通過五項任務條件。** 看到 Qwen 開發誤差後、保留測試前才新增 Lab 和 Lab+Δ，沒有改動主要假設。Lab 用 1,888 個人工答案，兩題都對為 65.52% 和 76.06%。相對 Wide 為 +5.25 [0.75, 9.73]、+2.81 [−1.35, 7.27] 點。Qwen 的原題保留區間下限 −4.58 點，接近 −5 門檻。MiDashengLM 比完整音訊低 4.94 點。Lab+Δ 有 66.15% 和 76.98%，追蹤完整音訊反應變化的誤差在兩模型都下降。相對 Lab 的正確率差異在兩模型都未排除零。不要用保留測試替兩個模型各挑贏家。
- **檢查已通過。** 每個方法六個種子分開作答，每段 32 或 28 KiB，每題四個聲學位置、一次模型呼叫。兩種 20,000 次重抽分別使用 50 對錄音及錄音加種子。模型未在 100 段上執行前已發布設定、程式、權重和輸入雜湊。兩個 reader 都在 RTX A6000 完成寫入與獨立程序讀取。CPU 重建 7,400 份檔案逐位元組完全相同。第二套 NumPy 程式逐模型重算 1,074 個估計及兩組區間，相符。
- **執行紀錄。** Qwen 人工答案訓練曾收到三次 SIGTERM，原因不明。確認前一程序結束後以同一個單卡鎖續跑，已完成的檔案經驗證保留，未完成組從原種子重啟。兩方法在同一組硬體相同，只有 Qwen 人工答案種子 23 用 RTX 6000 Ada，其餘適應訓練均用 RTX A6000。主實驗、新錄音推論和離線核對都已結束。前一份課程包另留在本機的 final_event_k4/paper/four/build/reviewed/。

## 12 月 19 日獨立審稿後的修訂

首題正解與模型預測必須分開。改變訓練配對會反轉追問相對於首題正解的方向。原題和追問是同一記憶上的兩次獨立呼叫，沒有將上一個回答傳給下一題。Oppose 的原題單題正確率只有 18.99%、25.28%，原題預測與追問預測仍有 90.54%、80.55% 相同。第 3 頁和[額外重算](final_event_k4/four_query/prediction_check.json)標示為事後分析。第 7 頁表 2 區分完整系統改善與同一 Cued 的提示替換。當時審稿版第 8 頁記錄 MiDashengLM 的免訓練四分段對照在舊 80 段上通過五項條件，現已換為 100 段測試。第 16 頁補上第二批的名稱等權、排除先導種子及保留舊成功試次的結果。頁數未增加。

## 四向量研究主線

同樣的 32 或 28 KiB，前一版能把重點延到讀取時再決定，但可能要讀 256 或 51 個聲學位置。新版在第一題出現前把聲音存成四個 BF16 向量。讀取時停用音訊介面，每次只給凍結的語言模型這四個向量和當前問題，呼叫一次。兩模型各六次獨立訓練。題目正確率與成對答對率分開報告。

- [第一批](final_event_k4/four_query/PLAN.md)使用訓練用過的 26 種名稱，80 組新聲源。Qwen2-Audio 的換題成對答對率從 6.96% 到 69.28%，MiDashengLM 從 5.77% 到 71.93%，原題分別 +4.57 和 +12.04 點。[補齊對照後](https://github.com/JianBin0218/mai-final/commit/36dc6dda151637f61c7c3dd3c5116a1e2a2db95c)，逐筆從四位元檔案重建 12,288 份 Fixed，核對兩模型各 117 筆封存估計以及六組檔案雜湊。所有結果與暫停快照相符。
- 舊的 64 組保留名稱上，Qwen 的 Fixed 只有 42.01%，原題相對舊方法損失 8.89 點。沿用權重，把打分轉到完整編碼器座標，並對未壓縮的特徵加權。這使得 Wide 到 52.56%。對另外兩批歷史 128、64 組的改善為 11.96、6.02 點。全部屬回溯分析。
- [第二批設計](final_event_k4/four_query/TRANSFER.md)與[聲源清單](https://github.com/JianBin0218/mai-final/commit/3fd1c97edab85819768ea88f0916a3ca753f1bba)在取得新音訊前已固定，[程式與查核](https://github.com/JianBin0218/mai-final/commit/79c0045808896f22e76d797aa332adadbba419dc)也早於推論。共 80 組，320 個未用過的聲源，320 位不同上傳者。31 種名稱已在先前評估用過，但未出現在寫入器訓練。不可推論成模型預訓練從沒見過的概念。
- [第二批結果](https://github.com/JianBin0218/mai-final/commit/3fc6acb2323d8a08258eded893d024c20a6e8d11)的兩項預定檢驗都通過。Qwen 原題參考 37.99%，換題 7.11%，Fixed 33.92%，Wide 40.48%。只換分數 33.83%，只換被加權的特徵 40.42%。進一步只恢復投影捨棄的部分有 40.52%。MiDashengLM 對應原題 43.57%、換題 6.56%、Fixed 61.11%、Wide 62.73%。兩個模型都是四個向量，容量隨模型寬度而異。看各模型內同批的成對差距和 95% 區間。
- 在已使用過的 Clotho-AQA 80 段自然錄音與 320 題人類提問上，Wide 的成對答對率為 63.28%、72.24%。Qwen 原題差距的區間下限為 −7.32 點，沒達到 −5 點。MiDashengLM 達標，但比完整音訊低 12.45 點。這是開發資料的歷史結果。新版表 3 使用前述 100 段新錄音。免訓練的三種同長度對照見第 16 頁。
- 互動頁可離線核對 465,920 筆 A/B 決策。講稿中的兩個連結可直接展示 Qwen 第 79 組的電話聲和第 75 組的餐具聲。兩例是看過結果後挑的改善與退步，跨六次訓練和兩種選項順序都成立。資料夾 `final_event_k4/paper/four/build/listen.html` 可聽本機 640 段混音，對外的 HTML 和 ZIP 都不含錄音。

## 本機交付檔

在 `final_event_k4/paper/four/` 開 `speaker.html`。正文 8 頁、參考文獻 2 頁、附錄 7 頁，共 40 筆引用、6 張圖和 16 張表。已核對其中 15 張數值表的 1,290 個小數。海報為 A0 直式。講稿中英文各可印一頁 A4。

互動頁以兩種語言、四種螢幕寬度檢查。五個受控檢視核對了 1,473,536 筆原生 A/B 決策的顯示，其中 48 組新聲源在兩個檢視重複出現。四批資料共 248 組聲源，本機 `build/listen.html` 可播放全部 992 段混音。自然錄音另含 720 種訓練配對、逐次成績和允許重訓一次的估算。公開展示和 ZIP 均不含音檔。

| 檔案 | 項目數 | bytes | SHA-256 |
|---|---:|---:|---|
| `audio-memory-four-demo.zip` | 4 | 699,205 | `38be668133d037961a6fac418a1bcd70d048bc8284e02827b2df04be704a3a16` |
| `audio-memory-four.zip` | 15,085 | 284,417,622 | `a191d8cb51f62ad8d1b7866b3c5421bbbdd24071d06e7436f74c09930b39f74d` |

已從乾淨目錄以 CPU 重算封存選項分數衍生的指標，重編兩份 PDF 和兩個網頁並逐位元組核對。兩份 ZIP 留在本機。GitHub 收錄原始碼、分數、凍結寫入器權重、圖文和[檢查紀錄](final_event_k4/paper/four/release.json)，可在專案根目錄以 `taskset -c 0-3 python3 -B final_event_k4/paper/four/bundle.py` 重建兩檔。上一版的 PDF、HTML 和 ZIP 保留在本機 `final_event_k4/paper/four/build/reviewed21/`。

## 執行環境

共用帳號同時最多一張實體 GPU。CPU 0–3，單執行緒數值運算。沿用 `four_query/launch.py` 的單卡鎖。可直接等待，不設喚醒事件或額外排程。這段取代舊紀錄中的喚醒流程。重試前先確認原作業是否仍在執行。

## 2026-12-16 04:06 台北時間，依使用者要求暫停

**本節為 12/16 暫停時的歷史紀錄。** 本機沿用上面的 worktree 和分支。保留未提交的程式、分數、權重和論文草稿。這批新結果還沒有合併到 main。完整可交的是已合併的 17 頁版。

- 主判準已由實際存檔重讀的兩模型各六個種子驗證。新收 80 組共 320 個不同聲源與上傳者，26 種訓練見過的事件名稱。Qwen 的原題／換題基準是 64.71%／6.96%，Fixed 兩者都是 69.28%，單題 84.17%。MiDashengLM 對應為 59.88%／5.77%、71.93%、85.55%。換題成對率增加 62.32／66.16 個百分點，原題增加 4.57／12.04 個百分點。兩套重抽都通過。原題的整體保留不表示每一對都保住。
- 只讀兩模型主比較的本機快照在 `final_event_k4/four_query/build/paused-primary.json`，SHA-256 為 `86ac2bbec6257eb9bb40e69e452092c362aaf935c21744a9f884e6fa27e99524`。可用同目錄 `paused_primary.py` 重新核對。正式結果須等對照收完再用 `replay.py` 產生。
- Qwen 四組資料、所有對照、6,144 筆單檔重建和獨立 CPU 重算都已完成。之前的 64 組未見名稱，原題基準 50.90%，換題基準 8.04%，Fixed 42.01%，未通過原題保留。新 80 組的 Cued 給當前題時 59.78%，改給早先題為 28.50%。較晚提出的完整寬度測試只做了 CPU 公式與開發檔驗算，排隊的 GPU 寫檔已取消，沒有新分數。方法和判斷條件在 `four_query/README.md`。不可把這項探索誤當原本確認性實驗。
- MiDashengLM 已完成 Fixed 與 current 的六個種子。原程序於 current 第六個檢查點寫完並通過驗證時停止，操作者主動中止的結束碼可忽略。其餘對照未完成。下次從 `replicate dasheng repeat prior alternate` 開始，沿用 `launch.py` 的單卡鎖。原有的 `dasheng-controls.log` 要保留，改用新檔或附加寫入。
- 接著做 MiDashengLM 的 `serialize.py`、`trials` 靜態與 current、`collate.py`、`check_records.py`。已有的 dev 和 fresh 固定版由程式核對後略過。用兩模型的 `test_cpu.py` 和 `replay.py` 產出與核對 `results.json`。GPU 與 CPU 具體命令見 `four_query/README.md`。需要最新 torch 的 CPU 程式可以將 `final_event_k4/reuse/build/cuda13`、`final_event_k4/reuse`、`final_event_k4/four_query` 的絕對路徑依序放入 PYTHONPATH。另有 `width_trials <model> write fresh unseen`、`width_trials <model> read fresh unseen` 與 CPU 的 `width_replay.py --initial`，只在恢復後進行。
- 新稿 `final_event_k4/paper/four/` 仍在本機。待補齊真實結果、討論與限制，重建文件、海報、互動頁與中英導覽，驗證印刷版、封裝和離線重現。不要發佈 `build/` 排版測試、原音訊或本機快取。舊的展示檔仍對應原課程版，勿混用。

## 已合併的課程版

**When to Bind a Question to Audio Memory** 把錯誤診斷、可達表現的上界和具體修復放在同一個問題上。使用者在第一版合併後希望把時間用在找到解法。這版已在固定每段儲存量的條件下，驗證可供後續提問的記憶。最簡短的說法是先存聲學特徵，在有當前問題時才做判斷。

使用 cml30 既有 worktree `/tmp2/b12902071/codex/state/worktrees/audio-memory-paper/mai-final`，分支 `study/query-transfer-paper`。登入位置 `/tmp2/b12902071/m_final/SESSION_HANDOFF_2026-12-12.md` 連到這裡。第一版訓練實驗已合併於 `926e9c9a`。這份紀錄說明合併前的本機分支、方法、實驗規格、分數與報告。不要以舊的 main 或另一個 worktree 的內容覆蓋。另一個教學 session 的 `final_event_k4/coupling/LEARNING.md` 和本研究分開保留。

### 直接開啟

- **正式稿用 [17 頁獨立 PDF](final_event_k4/paper/submission/report.pdf)**。CVPR 主文 8 頁、文獻 2 頁、精選附錄 7 頁。第 1 頁用封存的笑聲、打字和引擎案例，第 6 頁分開說明同檔案換問題及與原系統比較，第 7 頁追查跨名稱失敗與修復，第 8 頁報告真人問題和位置限制。附錄共 10 張表。所有附錄引用都留在同一份 PDF。
- **報告與程式交付包**在 `final_event_k4/paper/submission/audio-memory-final.zip`。最上層的 `report.pdf` 是正式稿，`code/` 保留研究封存內容與正式稿原始碼。[重建與分頁指南](final_event_k4/paper/submission/README.md) · [封存雜湊與逐頁核對](final_event_k4/paper/submission/release.json)。ZIP 不進 Git，可從乾淨 checkout 以 `taskset -c 0-3 python3 -B final_event_k4/paper/submission/bundle.py` 還原。
- [中英雙語的三分鐘導覽](final_event_k4/paper/reuse/tour/start.html)讓觀眾先切換第一題再切換現在的問題。[完整互動頁](final_event_k4/paper/reuse/explorer.html)可查個別答案、失敗、計分和區間。下載後用瀏覽器開啟。
- [56 頁技術報告](final_event_k4/paper/reuse/reuse.pdf)保留完整碼率、快取、單一總分核對和附加對照。[舊版 10 頁文章](final_event_k4/paper/reuse/article.pdf)會到同一目錄尋找 `reuse.pdf`。展示包仍放這兩份研究版本。正式稿和 [A0 直式海報](final_event_k4/paper/reuse/poster.pdf)沿用 `Multimodal AI Final Project`。課程原檔列 12/23 海報截止，12/24 現場展示，12/30 報告與程式截止，目前尚未代為繳交。
- [中文摘要](final_event_k4/reuse/README.md) · [口試稿與反例](final_event_k4/paper/reuse/PRESENTATION.md) · [研究貢獻與前例](final_event_k4/reuse/POSITIONING.md) · [實用指令](final_event_k4/reuse/INTERFACE.md) · [數字總表](final_event_k4/reuse/estimates.csv) · [欄位說明](final_event_k4/reuse/DATA.md) · [完整執行歷程](final_event_k4/reuse/RUN_LOG.md)
- 本機可試聽 `final_event_k4/paper/reuse/build/listening.html`，含六段實驗混音和三個案例。此檔保留在本機，公開封存包只含[產生程式](final_event_k4/paper/reuse/listen.py)、音量輪廓和作答紀錄。需要保留既有音訊、權重和向量快取。

### 報告主張與界線

1. **訓練操控和上界。** 共訓練 60 份寫入器。三種受控條件只改正確讀取題配到哪份記憶，就能把錯誤方向翻轉。單靠 Balanced，原題成對率在兩模型都大跌。從同答行為可得換題成對率上界。問題無關的寫入配合只讀當前問題，在完整對稱的測試上有 $P=M$。因此關鍵是保住原題。[前作](final_event_k4/coupling/primary.json) · [推導](final_event_k4/reuse/BOUNDS.md)
2. **同容量的解法。** 80 組新 FSD50K 聲源和熟悉名稱的主測試中，換一個聲音，兩段都答對才算成功。每段檔案含標頭 32 或 28 KiB。Qwen2-Audio 使用 Rebind，6.78% → 65.74%。MiDashengLM 使用 Direct，5.40% → 69.69%。原題變化為 +0.59、+7.46 點。另在同一個檔案、寫入器和呼叫次數下，只換成當前問題，增益 +58.97、+57.05 點。[主測試](final_event_k4/reuse/decisions.json) · [獨立核算](final_event_k4/reuse/primary_receipt.json)
3. **第一次失敗與修正。** 遇到寫入器沒見過的名稱，Frame 讓 Qwen 原題退 11.15 點。Adaptive 改為逐段估計方向，需把方向也算入預算。在另外 128 組沿用保留名稱和 64 組全新名稱上，兩模型的完整檔與固定半檔都通過。Qwen 在後者兩段全對仍只有 34.05%。[新聲源](final_event_k4/reuse/followup_checks.json) · [部分讀取](final_event_k4/reuse/prefix_checks.json)
4. **真人問題。** 80 段獨立錄音、320 道是非題上，按需讀取把兩題全對率從 15.03% 增至 65.31%，22.90% 增至 83.13%。答題判定通過。Qwen 傳輸只省 28.85%，預定聯合判定失敗。另在 164 段的 328 道短答題上，兩模型分別答對 124 與 158 題，原音為 128 與 161 題。正式評分接受三份答案中任一份，兩模型通過五點保留要求。後續的敏感度分析發現，改採多數且允許三人分歧時只接受一個答案，MiDashengLM 存在未過的判法。沒有充分證據說短答比同容量 Opus 準。[是非題](final_event_k4/reuse/field_decision.json) · [短答](final_event_k4/reuse/reply_decision.json) · [選擇答案的影響](final_event_k4/reuse/REFERENCE_KEYS.md)
5. **適用條件。** 主測試每次展開 256 或 51 個位置。事先選出的 128 和 8 也過，兩模型限制為四個聲學位置都沒守住原題。另兩個模型家族沒有穩定通過第一版方法。不能外推長對話、通用新名稱、隱私或所有硬體加速。[位置](final_event_k4/reuse/position_checks.json) · [家族](final_event_k4/reuse/BINDING_EFFECTS.md)
6. **舊路由已結束。** [186 題 CPU 按錄音分折](final_event_k4/evidence_scope/gain_route/README.md)每模型重聽 149 題，相對原路由是 +1、+3、−4 題。沒有擴大路由錄音。現在的按需讀取會先看半檔分數，與當初的聽前預測使用不同資訊。

### 主測試的獨立覆算

[展示包的核對程式](final_event_k4/paper/reuse/tour/exact.py)只需 Python 標準函式庫和 `explorer.html`。它以整數運算算出這 80 組聲源的完整經驗重抽分布。加上 `--crossed` 會把六份寫入器的全部 46,656 種有序抽法一起計入。兩個模型的換題增益區間下限為 +53.74 和 +59.35 點，原題變化下限為 −2.02 和 +0.89 點。兩模型的三項主判定皆維持通過。這是事後檢查模擬誤差，文章仍採預定的 20,000 次重抽。[完整分布與公式](final_event_k4/paper/reuse/tour/EXACT.md) · [結果](final_event_k4/paper/reuse/tour/exact.json) · [從原始統計陣列另做卷積核對](final_event_k4/paper/reuse/tour/check_distribution.py)

### 重現及操作

- 正式稿以 `bash final_event_k4/paper/submission/build.sh strict` 編譯並檢查。封存所附程式在另一個空目錄能重建位元相同的正式 PDF。獨立研究副本移除 240 份輸出後，CPU 重播 152 步全部成功，13,710 個內容檔案的雜湊都相符。這輪沒有新 GPU 推論。Qwen 兩批新聲源中救回的原題分別為 1,857／2,046 和 528／577。原本兩種方法都答對、換碼後失去的次數為 65 和 37。舊分數排序顛倒或相同但救回的次數為 164 和 35，兩欄都由封存欄位自動產生。
- 在 worktree 根目錄從乾淨 checkout 執行 `taskset -c 0-3 python3 final_event_k4/paper/reuse/restore_archive.py` 還原完整 `audio-memory-reuse.zip`。執行 `taskset -c 0-3 python3 final_event_k4/paper/reuse/tour/build.py` 另建約 2.3 MB 的 `tour/audio-memory-tour.zip`。解壓小包後開 `START.html`。完整包與展示包都不含原始錄音或基礎模型。
- `bash final_event_k4/paper/reuse/build.sh cpu` 從分數重播，`replay` 另排版，`source` 再接回本機快取。參閱[重現指引](final_event_k4/paper/reuse/REPLAY.md)及[獨立小包](final_event_k4/paper/reuse/tour/README.md)。
- GPU 工作均結束。延伸研究共 136 個模型程序，含 6 個非零退出，最高並行為 1。[事件](final_event_k4/reuse/run_events.jsonl)與[審核](final_event_k4/reuse/execution.json)保留所有啟動、恢復和結束紀錄。最後一個 GPU 程序於台灣時間 12/15 05:37 結束。若重做請由 [new_run.py](final_event_k4/reuse/new_run.py) 建新輸入目錄。沿用開頭的單卡與 CPU 配置。

[無音訊獨立重現](final_event_k4/paper/reuse/release.json)使用 Python 3.10.12 與 NumPy 2.2.6，重建 240 個檔案。兩版論文和海報各頁畫面都與封存版一致。完整 ZIP 共 13,711 個檔案，SHA-256 為 `95afce5749887a34442f7157b5f662daa8bdfb5de5d9985c88b053807f59f163`。獨立的 Git 匯出副本在沒有原音訊與基礎模型的環境也重建同一雜湊。完整包內含小型寫入器權重、投影矩陣、雙語導覽和完整分布核對程式。

[接回原音訊與快取的獨立核對](final_event_k4/paper/reuse/source-replay.json)從刪除既有輸出的解壓副本重建 249 個檔案，與無音訊版產出相同的 ZIP。兩版論文及海報逐頁相同，試聽頁的雜湊也吻合。整合導覽後重新排版，只有完整版第 11 頁的附錄索引文字與畫面變動。乾淨副本只保留 `cache` 中隨程式封存的公開標註表。停用網路後，152 個 CPU 步驟全部成功。逐一核對 13,710 個內容檔，雜湊全部吻合。這些測試重算已封存的輸出，沒有重新執行 GPU 推論。

[展示包清單](final_event_k4/paper/reuse/tour/tour.json)的 ZIP 雜湊為 `d357c7279db52cb3077d478cf88981c8574eff53a7e1668acc19361d08e3c7d1`。乾淨 checkout 重建兩個封存包均逐位元相同。只用解壓的完整包也可重建相同的展示包。另建 1,372 份必要輸入的獨立目錄，58 項推論前檢查皆通過，未夾帶本次測試模型的作答結果。展示包從 250,880 組原始選項分數核對答案。單獨解壓後用標準 Python 計算交叉重抽，結果與 `exact.json` 完全相同。兩種語言在 1220、390 和 340 像素寬的瀏覽器均通過顯示和互動測試。

<details>
<summary>2026-12-13 已合併的第一版與更早的交接，保留當時的研究判定</summary>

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

在 worktree 根目錄執行 `bash final_event_k4/paper/study/build.sh replay` 即可從分數重建主稿、海報和互動頁。只重算數字可用 `cpu`，重查本機音訊與完整向量用 `source`。重做 GPU 研究時請用 [prepare_run.py](final_event_k4/coupling/prepare_run.py) 另建輸入目錄，保留已完成的研究。沿用開頭的單卡與 CPU 配置。程式與資料放在 /tmp2 或 /tmp3。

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

遵循 cml30 登入公告及使用者的單卡要求。程式與資料放在 /tmp2 或 /tmp3。沿用既有 CPU 配置 `taskset -c 0-3 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` 與 worktree 的 `.venv/bin/python`。GPU 可與他人共用。共用帳號同時最多使用一張實體 GPU，同卡顯存足夠才併跑。本次綁定研究依序使用實體 GPU 0，兩模型皆已退出。後續依當時帳號佔用與顯存選卡。參考[單卡鎖與程序回收](final_event_k4/evidence_scope/reuse_reader/launch.py)。執行方式的最新說明見本檔開頭。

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

</details>

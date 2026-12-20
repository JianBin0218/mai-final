# When to Bind a Question to Audio Memory

[論文](report.pdf) · [A0 直式海報](poster.pdf) · [雙語三分鐘導覽](speaker.html) · [逐題檢視](four.html) · [實驗方法與單檔介面](../../four_query/README.md) · [核對紀錄](release.json)

**聽完錄音時，第一題會不會妨礙下一題？** 我們把「追問跟著首題的正解走」和「把問題換成現在要問的那題，記憶就更好用」分開測量。前者可以被訓練方式反轉。後者即使沒有完整的跟隨或反轉模式，仍可能很大。

[已合併的課程版](../submission/report.pdf)在相同檔案大小下保留聲學特徵，回答時可能讀入數百個向量。目前的 Fixed 在任何問題出現前就把聲音加權存成四個 BF16 向量，Qwen2-Audio 用 32 KiB，MiDashengLM 用 28 KiB。每題只拿這四個向量和目前的問題，呼叫一次凍結的模型。

## 先看第 1、3、4 和 7 頁

兩段錄音都從笑聲開始，一段接打字聲，另一段接引擎聲。問有沒有笑聲，兩段都該回答有。改問打字聲，就必須回答一有一無。兩段分開呼叫，選項順序相同，兩次都對才算成功。

**首題的正解與模型自己的預測有什麼不同？** 訓練時，每題的標註都保持正確。只改讀取時配到哪份記憶，追問就能傾向跟隨或反轉首題的**正解**。第 3 頁的 Oppose 讓兩個模型的首題單題正確率降到 18.99% 和 25.28%，但追問仍有 90.54% 和 80.55% 與模型自己的首題預測相同。模型從未接收上一次回答。這是[事後比對封存答案](../../four_query/prediction_check.json)的發現。

**知道兩種正確率和方向分數，還缺什麼？** 對同一個寫入器，固定聲音、讀取問題和選項順序，分別用兩個正解相反的首題寫入，再用當前題寫入。記原題成對正確率為 M，換題為 P，改回當前題的淨增益為 G = M − P。方向分數 S 是四格回答全跟隨首題真值的比例，減去全反轉的比例。

我們關心兩個首題在每段錄音上都給出相同回答時，改成當前題能找回多少答案。把這類的成對成功增加數減掉退步數，再除以**全部**試次，得到貢獻 J。只知道 M、P、S 時，J 能取到的最小值恰為 max(−P, M − 1)，以 0 到 1 計。這個值不會大於零，因此再精確的三個摘要也無法單獨證明 J 為正。第 12 頁給出完整可行範圍和構造證明，[驗算程式](../../four_query/review_region.py)涵蓋 4,096 種作答模式。

### 在新錄音上驗證提示的影響

先從舊 80 組熟悉名稱的錄音提出假設，再依[事前設計](../../four_query/review_protocol.md)於[封存](https://github.com/JianBin0218/mai-final/commit/7ec96803d34c5c84bab7129b572cf068a1128df5)後評估 40 組新聲源，每組產生四段混音。160 個來源的上傳者互異，18 種名稱在訓練時用過。以下只更換 Cued 的寫入提示，單位為百分點。95% 區間整組重抽聲源和六次訓練。

| 當前題相對於兩個首題的平均 | Qwen2-Audio | MiDashengLM |
|---|---:|---:|
| 全部試次的淨增益 G | +34.93 [29.70, 40.14] | +3.74 [0.52, 6.80] |
| 兩段都沒出現完整跟隨或反轉的貢獻 | +28.88 [23.55, 34.21] | +3.23 [0.20, 6.07] |
| 其中兩個首題同答的貢獻 J | +20.89 [16.28, 25.70] | −0.13 [−2.60, 2.16] |

前兩行在兩個模型上都通過原訂判準。即使完整跟隨和反轉的數量沒有互相抵消，方向也不足以解釋全部損失。**更強的同答假設只在 Qwen 得到支持。** MiDashengLM 有 80.08% 的試次屬於同答，但這些試次帶來的改善和退步各占全部的 5.00% 與 5.13%。其餘有改口但未形成完整方向的試次貢獻 +3.36 點。去掉開發用的種子 17 後，MiDashengLM 第二行的區間為 [−0.23, 6.16]，結果對訓練次數敏感。

即使允許事後看正解，分別在每段錄音為每一題挑較好的首題回答，Qwen 直接用當前題寫入還高出 12.68 點。MiDashengLM 則低 5.76 點。這只限制從兩個現成答案中挑選所能達到的成績。結果無法判定換解碼器能否讀出其他資訊，也不代表對所有可能的首題都不敏感。

### 把首題寫入器的訓練量補齊後，還有優勢嗎？

第 7 頁表 2 的 Matched+ 沿用原本的語言模型寫入器。它和 Cued、Fixed 都用相同的 1,344 段混音，批次大小 24，共看過 10,752 次問題，更新 448 次。三者用相同選項規則，參數量、運算量、訓練時間和最佳化設定仍有差別。第 13 頁列出訓練成本，另比較三種方法各自從八個開發設定選出的版本。

| 新 40 組 | Matched+ 原題 | Matched+ 換題 | Fixed 原題和換題 | Fixed 原題差異（點） | Fixed 換題差異（點） |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | 69.38% | 6.12% | **67.16%** | −2.21 [−6.95, 2.19] | +61.04 [54.57, 67.37] |
| MiDashengLM | 63.57% | 6.21% | **68.72%** | +5.16 [0.03, 10.68] | +62.51 [56.68, 68.39] |

我們要求原題差異的 95% 下限至少為 −5 點，換題增益和單題準確率下限分別高於 0 點和 50%。相對於只用 192 段的 Matched 和兩種 Cued，Fixed 在兩模型都通過。**相對於 Matched+，Qwen 無法排除原題退步超過五點。** 分別挑開發設定或獨立重抽兩邊的訓練種子，都得到相同判定。換題優勢仍清楚。

原來的[熟悉名稱測試](../../four_query/results.json)使用另外 80 組，Fixed 在 Qwen 和 MiDashengLM 分別達到 69.28% 和 71.93%，通過相對於 192 段基線的三項要求。這一批在新的提示分析中算作探索資料。見第 15 頁的完整對照與[逐項核對](../../four_query/review_study.md)。

### 改變被加權的聲學特徵，能找回什麼？

舊資料上，Qwen 用 Fixed 回答寫入器訓練沒用過的題目時，原題成對答對率降了 8.89 個百分點。我們沿用相同權重，讓 Wide 直接對編碼器輸出打分並加權，不再先把所有聲音投影成四位元係數。存檔大小、向量個數和讀取程序都相同。

[第二批測試](../../four_query/TRANSFER.md)先固定判準和聲源，再取出 80 組新錄音。這 31 種題目名稱已在先前評估出現過，都沒用於寫入器訓練。預訓練仍可能接觸過相關概念。

| 模型 | 舊系統原題 | 舊系統換題 | Fixed | 只換打分 | 只換被加權特徵 | Wide |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio | 37.99% | 7.11% | 33.92% | 33.83% | 40.42% | **40.48%** |
| MiDashengLM | 43.57% | 6.56% | 61.11% | 61.28% | 62.79% | **62.73%** |

Wide 在兩模型都通過三項條件。額外重算同批 Qwen 的原題差距，同時重抽整組錄音與訓練種子時，Fixed 的 95% 區間下限為 −9.24 點，Wide 為 −2.67 點，跨過了 −5 點的保留門檻。Qwen 的三個預定比較也都通過。只恢復投影保留範圍之外的聲學特徵就有 40.52%，只修正範圍內的誤差為 34.36%。這項補充分析顯示，Qwen 的改善主要來自投影原先捨棄的聲學資訊。絕對答對率仍只有約四成。Qwen 原先答對的 2,918 個重複試次中，Wide 留住 2,000 個，另有 1,109 個新成功。兩種選項順序都必須答對時，Wide 相對 Fixed 的提升為 5.94 點 [3.02, 8.80] 和 1.69 點 [−0.13, 3.46]。這是額外的事後檢查。

### 自然錄音上，什麼方法能保住原題？

前期用過的 [80 段 Clotho-AQA 錄音](../../four_query/human.json)改供開發。我們先[封存評估設定](https://github.com/JianBin0218/mai-final/commit/e9baab822faeae7668c9ab47de37112585ceb367)，再於另外 100 位上傳者的 100 段錄音上評估 400 道人工是非題。這裡改為同一段錄音問兩題，一題應答有，另一題應答沒有，兩題都答對才得分。Matched 原題可為各題分別寫入，換題和 Lab 都共用一份記憶。所有結果只使用公開訓練與驗證資料。

成對換題須優於原始 Matched、純文字和交換錄音三個對照，換題單題須高於 50%，原題差距也須保住 −5 點。這五項都看 95% 區間下限，同時檢查只重抽錄音交換對，以及一併重抽訓練的結果。和完整音訊或未調整的 Wide 比較是額外的問題。

在[最初六次訓練](../../four_query/natural_study.md)中，Diff 只從完整模型學習，使用另外 472 段錄音的 7,552 次分數。相對 Wide，Qwen 改變 −3.27 [−7.08, +0.42] 點，MiDashengLM 改變 +4.13 [+0.19, +8.21] 點。只有後者通過主實驗。次要對照 Lab 另用了 1,888 個人工答案，兩模型都通過當時的五個條件。

**六次訓練怎麼配對會影響判定。** 當時把兩組訓練裡相同編號的種子綁在一起重抽，Qwen 的原題下限為 −4.58 點。算完所有可能重抽的權重，同樣配對給出 −4.625 點，兩邊獨立重抽則為 −5.104 點。六次訓練共有 720 種配法，Qwen 有 296 種過關，MiDashengLM 全部過關。配法不影響平均，只影響不確定性。

我們[鎖定每種方法另十次訓練](https://github.com/JianBin0218/mai-final/commit/affb6f40499edde427fe70bdcf9611fd829b0ce5)，沿用同一批 100 段。各方法共用 50 對錄音的重抽結果，Matched 和 Lab 分開抽訓練，Wide 和由它調整的 Lab 同抽，共 100,000 次。表內 Matched 為原始 192 段混音的版本。

| 十次新訓練 | Qwen2-Audio | MiDashengLM |
|---|---:|---:|
| Lab 成對正確率 | 60.14% | 75.11% |
| Lab 減 Matched 原題（點） | +0.59 [−13.84, +10.69] | +25.16 [+17.08, +33.36] |
| Lab 減 Matched 換題（點） | +46.10 [+32.11, +55.91] | +49.89 [+42.73, +56.51] |
| Lab 減 Wide（點） | +4.93 [+1.14, +9.00] | +2.03 [−1.98, +6.31] |
| Lab 減完整音訊（點） | −2.24 [−16.24, +6.94] | −5.89 [−10.04, −1.99] |
| Lab 減另六次 Matched+ 原題（點） | +4.24 [−10.74, +15.40] | +19.78 [+12.92, +26.93] |

**十次驗證只有 MiDashengLM 通過五項條件。** Qwen 只重抽錄音時，原題差異區間為 [−2.85, +4.09]。一併重抽訓練時，即使把容許退步放寬到 10 點也無法過關。要求兩種選項順序都答對、排除逐字重複的題目、只留三票一致的題目或上傳者完全隔開的 24 對，都保留這個差異。這表示原題保留的證據不足，無法由此判定平均一定退步。

Qwen 種子 2015 在第二輪訓練的單題正確率為 48.64%，在開發集的成對正確率為 4.30%。轉成 Wide 後，自然題對得 3.875%，人工標註調整後得 3.625%。其他九次 Lab 為 63.25% 至 69.375%。我們保留十次結果，另訂[訓練穩定性檢查](../../four_query/stability.md)。

**新錄音的限制。** 排除已用的錄音和上傳者後，僅剩一段符合兩正兩負條件。因此另取 20 段同時有正負標籤的驗證資料，17 段三正一負、3 段一正三負，組成 10 對錄音。每段等權，每段內的所有異答題對等權。永遠答「有」就有 67.5% 單題正確率，成對答對率為零。這批兩模型都沒通過五項條件，Qwen 未能確認原題保留，MiDashengLM 未能確認優於純文字。這批資料不和原先 100 段合併。

### 只看 Qwen，訓練失敗會重現嗎？

看到種子 2015 的表現後，我們[先決定樣本量與警示條件](https://github.com/JianBin0218/mai-final/commit/660e748127f4a8f10f7265c616d6648e68c81784)，再把 Qwen 的原始 Matched 和 Fixed 各另訓練 30 次，為每個 Fixed 都做 Wide 轉換和 Lab 訓練。警示只看第二輪完整訓練的單題正確率是否不超過 50%。[評分前封存所有權重與警示](https://github.com/JianBin0218/mai-final/commit/ac3cacd5439f098f654f17aa371cdf2137de24c8)，不依開發或測試成績選擇。

Matched 為 0/30，Fixed 為 1/30，發生率的單側 95% 二項上限分別為 9.50% 和 14.86%。Fixed 種子 4124 的第二輪訓練正確率為 48.34%，開發題對為 12.89%。在 100 段錄音上，Wide 為 4.125%，Lab 為 4.750%。其他 29 次 Lab 為 62.625% 到 70.000%。**訓練失敗再次出現，人工標註也沒有救回這一次。**

| 另 30 次全數保留 | 100 段平衡錄音 | 另 20 段不平衡錄音 |
|---|---:|---:|
| Lab 成對正確率 | 64.53% | 42.97% |
| Lab 減 Matched 原題（點） | +4.01 [−3.05, +10.65] | +6.94 [−1.39, +16.53] |
| Lab 減 Matched 換題（點） | +52.28 [+46.01, +57.85] | +33.29 [+21.00, +45.61] |
| Lab 減 Wide（點） | +5.21 [+1.75, +8.64] | +9.64 [+2.78, +16.39] |
| 若警示後允許重訓一次，Lab 改變（點） | +2.06 [0.00, +6.03] | +1.28 [0.00, +4.13] |

**這次 Qwen 在兩批錄音都通過原訂五項條件。** 原 100 段的下限通過 −5 點但未達 −3 點。這批沒有新錄音，沒有重驗 MiDashengLM 或 Matched+，也不跟六次、十次或十六次合併。它表示訓練結果的抽樣會改變對 Qwen 的判定。原來的雙模型驗證仍然未通過。

允許警示後重訓一次是次要估算。兩邊各列舉 30 × 29 種有序選擇，第二次一定接受，每題照樣只讀一份檔案。Fixed 平均要訓練 1.033 次。只出現一個警示時，重抽 30 次有 36.17% 的機會一次也沒抽到。這時重訓的估計效益為零。原 100 段在重訓政策下對 Matched 的差距為 +6.07 [+0.48, +11.74] 點，**政策本身增加的分數仍無法排除零**。

**硬體核對。** 在原 100 段上固定十次訓練時存下的記憶、權重和批次，把讀取由 RTX PRO 5000 Blackwell 移到 RTX A6000。每模型 56,000 個 A/B 決策中，Qwen 改變 268 個，MiDashengLM 改變 413 個。原題差距的下限改為 −13.65 和 +17.00 點，判定不變。這只核對讀取硬體的影響。

[三十次逐筆結果](../../four_query/stability_results.md) · [硬體核對](../../four_query/evidence/review/retrieval.json) · [論文第 8、17 頁](report.pdf) · [完整對照與限制](../../four_query/review_study.md) · [六次訓練的精確計算](../../four_query/review_exact.py) · [十次新訓練的結果](../../four_query/evidence/review/human.json) · [獨立核對](../../four_query/review_human_test.py)

## 互動展示

下載[論文](report.pdf)、[海報](poster.pdf)、[講稿](speaker.html)和[逐題檢視](four.html)，放在同一個資料夾，從 `speaker.html` 開始。中英文講稿各可列印一張 A4。展示使用封存的 A/B 回答，可完全離線操作。

- 開啟 `four.html#knock-zh`。在較早的 80 組中，第 11 組兩段都先出現笑聲，接著分別是敲門或拍手。固定問「有沒有敲門」，輪流讓寫入器先看呼吸、笑聲和敲門題。種子 17、選項 A 為「有」時，前兩種提示都讓 Qwen 兩次答「沒有」，MiDashengLM 兩次答「有」。只有看敲門題時，兩者才都分辨出來。這是事後選出的例子。
- 開啟 `four.html#confirmation-zh`，查看新增的 40 組。切換模型、寫入器、聲源、題目、選項與訓練種子。觀察每個問題的實際回答，再比較摘要數字允許的範圍和逐題算出的值。這個範圍描述只保留摘要時會失去哪些資訊。信賴區間則衡量換一批樣本或重新訓練的變動。
- 開啟 `four.html#mixture-zh`，拖動滑桿比較原題和換題比例不同時的成對分數。這是看到 Qwen 的結果後加的計算，固定兩類題目各自的分布。每個比例的區間只適用於該比例。
- 開啟 `four.html#natural-zh`，比較自然錄音上原本六次、另做十次和合計十六次訓練的區間。切換 −3、−5 和 −10 點，查看判定對容許退步幅度的敏感性。原訂門檻是 −5 點。切到 Qwen，可查看 10 次與另 30 次訓練中的每一筆結果，在下方切換種子 2015 和 4124，並比較允許一次重訓對兩批錄音的估計影響。
- 在保留名稱測試，`four.html#phone` 展示 Wide 找回電話聲，`four.html#cutlery` 展示 Wide 漏掉餐具碰撞。這兩個事後挑出的例子在 Qwen 的六次訓練與兩種選項順序都成立。

本機保有三批共 800 段測試混音時，執行 `viewer.py --listen` 可另建 `build/listen.html`，播放原始混音或只聽被替換的半段。公開頁和兩種 ZIP 都不含錄音。

## 查證

| 論文頁碼 | 研究問題 | 原始依據與重算 |
|---|---|---|
| 1–3 | 正確的讀取題標籤怎麼教出相反的捷徑？ | [配對實驗設計](../../coupling/PROTOCOL.md)與[首題預測](../../four_query/prediction_check.json) |
| 4、12 | 方向分數和正確率能推回哪些損失？ | [界限與精確驗算](../../four_query/review_region.py) |
| 5–6 | 在同一份聲學檔案上換提示有何影響？ | [首次測試](../../reuse/PROTOCOL.md)與[四向量公式](four_method.tex) |
| 6–7、13 | 首題寫入器得到相同訓練量後如何？ | [訓練紀錄](../../four_query/evidence/review/budget.json)與[測試前封存](../../four_query/evidence/review/lock-controlled.json) |
| 7、15 | 若兩個首題都得到相同回答，還能改善多少？ | [逐項分解](../../four_query/evidence/review/controlled.json)與[可選答案的上限](../../four_query/review_scope.md) |
| 8、16 | 未見名稱和免訓練方法效果如何？ | [遷移](../../four_query/transfer.json)與[四個位置的合併比較](../../four_query/merging.json) |
| 11、14 | 哪些資料參與過開發，哪些是補充測試？ | [抽樣規則](../../four_query/review_protocol.md)與[其他讀取方法](../../reuse/README.md) |
| 8、17 | 自然錄音的結論依賴哪個對照或重抽方法？ | [原始分析](../../four_query/natural_study.md)、[重訓與穩健性](../../four_query/review_study.md)與[新對照](../../four_query/review_reference.md) |

## Rebuild from the repository root

The two ZIP files stay outside Git. Use the released PDFs and HTML files for byte-identical copies. The first command rebuilds the small display archive alone. The second rebuilds both the display and course archives, including the code and saved evidence. Both use only the Python standard library.

```sh
v=final_event_k4/paper/four
taskset -c 0-3 python3 -B "$v/bundle.py" --demo
taskset -c 0-3 python3 -B "$v/bundle.py"
```

For a full replay use Python 3.10, NumPy 2.2.6, PyMuPDF, and TeX Live with pdfLaTeX, XeLaTeX, BibTeX, TikZ and Lato. The browser test additionally uses Playwright with Chromium. These commands require neither model weights nor audio. The checks compare estimates to the archived values, compile both documents, verify the print dimensions, exercise the saved decisions and rebuild the four display files from the extracted course archive.

```sh
q=final_event_k4/four_query
v=final_event_k4/paper/four
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -f restore_scores.py ]; then taskset -c 0-3 python3 -B restore_scores.py; fi
taskset -c 0-3 python3 -B "$q/test_cpu.py"
taskset -c 0-3 python3 -B "$q/replay.py"
taskset -c 0-3 python3 -B "$q/width_replay.py"
taskset -c 0-3 python3 -B "$q/transfer_replay.py"
taskset -c 0-3 python3 -B "$q/human.py"
taskset -c 0-3 python3 -B "$q/merging.py"
taskset -c 0-3 python3 -B "$q/prediction_check.py"
taskset -c 0-3 python3 -B "$q/natural_sources.py" check
taskset -c 0-3 python3 -B "$q/natural_score_test.py"
taskset -c 0-3 python3 -B "$q/natural_dev.py" check
taskset -c 0-3 python3 -B "$q/natural_label.py" check
taskset -c 0-3 python3 -B "$q/natural_lock.py" check
taskset -c 0-3 python3 -B "$q/natural_replay.py"
taskset -c 0-3 python3 -B "$q/natural_verify.py"
taskset -c 0-3 python3 -B "$q/review_lock.py" check controlled
taskset -c 0-3 python3 -B "$q/review_lock.py" check natural
taskset -c 0-3 python3 -B "$q/review_witness.py"
for stage in review_budget review_cues review_human review_scope review_device review_exact
do
    taskset -c 0-3 python3 -B "$q/$stage.py" complete || exit 1
done
for stage in review_cue_test review_region review_human_test
do
    taskset -c 0-3 python3 -B "$q/$stage.py" --complete || exit 1
done
taskset -c 0-3 python3 -B "$q/review_report.py" check
taskset -c 0-3 python3 -B "$q/review_stability.py" check
taskset -c 0-3 python3 -B "$q/stability_scores.py" complete
taskset -c 0-3 python3 -B "$q/stability_scores.py" audit
taskset -c 0-3 python3 -B "$q/stability_report.py" check
bash "$v/build.sh" strict
taskset -c 0-3 python3 -B "$v/viewer.py"
taskset -c 0-3 python3 -B "$v/check_viewer.py"
taskset -c 0-3 python3 -B "$v/bundle.py" --check
```

The saved SHA-256 checksums use the release environment. Different TeX installations may produce a different PDF. Rebuild the published ZIPs before replacing the PDF files with a local build. For a new training run, see the [model and dataset requirements](../../four_query/README.md).

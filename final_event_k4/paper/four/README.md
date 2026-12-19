# When to Bind a Question to Audio Memory

[論文](report.pdf) · [A0 直式海報](poster.pdf) · [雙語三分鐘導覽](speaker.html) · [逐題檢視](four.html) · [實驗方法與單檔介面](../../four_query/README.md) · [核對紀錄](release.json)

**在聽完錄音、還不知道問題時，就能存好回答時需要的四個向量。** 我們在兩批不同的兩段式錄音上，分別測試訓練用過和沒用過的問題名稱。先前[已合併的課程版](../submission/report.pdf)在相同檔案大小下保留聲學特徵，每題仍可能讀入數百個向量。這一版在寫入時學會依聲音內容加權，完成後只留下四個 BF16 向量。每段使用 32 或 28 KiB。換題時只輸入這四個向量和當前問題，呼叫一次凍結的語言模型。

## 先看第 1、3、7 和 8 頁

先區分首題的正解與模型預測。訓練時只改每道問題讀哪份記憶，就能讓追問傾向跟隨或反轉首題的**正解**。在第 3 頁 Oppose 條件下，Qwen 與 MiDashengLM 的原題單題正確率只有 18.99% 和 25.28%。追問仍有 90.54% 和 80.55% 與模型自己的原題預測相同。兩次呼叫互相獨立，沒有提供上一次回答。這是[事後比對原始分數](../../four_query/prediction_check.json)的結果。

第 1 頁用笑聲、鍵盤與引擎說明問題。對同一組錄音，改變第一題就能讓舊系統改口。第 7 頁表 2 改用獨立的 80 組 FSD50K 聲源。每次替換一種聲音，在相同選項順序下兩段都答對才計分。主比較使用六次訓練各自的答案，取正確率的平均。

| 模型 | 舊系統原題 | 舊系統換題 | 四向量原題與換題 | 換題增加的百分點與 95% 區間 |
|---|---:|---:|---:|---:|
| Qwen2-Audio | 64.71% | 6.96% | **69.28%** | +62.32 [57.68, 67.01] |
| MiDashengLM | 59.88% | 5.77% | **71.93%** | +66.16 [62.04, 70.25] |

表中的增益衡量整套系統，包括把 192 段訓練混音增加到 1,344 段。固定同一 Cued 模型和讀取問題，只把選擇器的提示從首題換到當前題，Qwen 從 28.50% 提高到 59.78%，MiDashengLM 從 66.28% 提高到 71.39%。這組對照才單獨測量提示的影響。

以上區間按整組聲源成對重抽。兩個模型都達到[事前訂出的三項條件](../../four_query/PLAN.md)。再把訓練種子一起重抽，結論相同。四向量的原題與換題正確率相等，來自測試的平衡設計和第一題不參與讀寫。即使兩者相等，仍可能一起很低。因此還須檢查原題表現。第 8 頁接著問，訓練沒用過的問題名稱能保留多少聲學線索。

### 改變被加權的聲學特徵，能找回什麼？

舊資料上，Qwen 用 Fixed 回答寫入器訓練沒用過的題目時，原題成對答對率降了 8.89 個百分點。我們沿用相同權重，讓 Wide 直接對編碼器輸出打分並加權，不再先把所有聲音投影成四位元係數。存檔大小、向量個數和讀取程序都相同。

[第二批測試](../../four_query/TRANSFER.md)先固定判準和聲源，再取出 80 組新錄音。這 31 種題目名稱已在先前評估出現過，都沒用於寫入器訓練。預訓練仍可能接觸過相關概念。

| 模型 | 舊系統原題 | 舊系統換題 | Fixed | 只換打分 | 只換被加權特徵 | Wide |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio | 37.99% | 7.11% | 33.92% | 33.83% | 40.42% | **40.48%** |
| MiDashengLM | 43.57% | 6.56% | 61.11% | 61.28% | 62.79% | **62.73%** |

Wide 在兩模型都通過三項條件。額外重算同批 Qwen 的原題差距，同時重抽整組錄音與訓練種子時，Fixed 的 95% 區間下限為 −9.24 點，Wide 為 −2.67 點，跨過了 −5 點的保留門檻。Qwen 的三個預定比較也都通過。只恢復投影保留範圍之外的聲學特徵就有 40.52%，只修正範圍內的誤差為 34.36%。這項補充分析顯示，Qwen 的改善主要來自投影原先捨棄的聲學資訊。絕對答對率仍只有約四成。Qwen 原先答對的 2,918 個重複試次中，Wide 留住 2,000 個，另有 1,109 個新成功。兩種選項順序都必須答對時，Wide 相對 Fixed 的提升為 5.94 點 [3.02, 8.80] 和 1.69 點 [−0.13, 3.46]。這是額外的事後檢查。

### 自然錄音上，什麼方法能保住原題？

前期用過的 [80 段 Clotho-AQA 錄音](../../four_query/human.json)改供開發。我們先[封存評估設定](https://github.com/JianBin0218/mai-final/commit/e9baab822faeae7668c9ab47de37112585ceb367)，再於另外 100 位上傳者的 100 段錄音上評估 400 道人工是非題。每對問題出自同一段錄音，一題應答有，另一題應答沒有，兩題都答對才得分。這和前面在兩段混音上問同一題的測試不同。

| 方法 | Qwen2-Audio | MiDashengLM |
|---|---:|---:|
| Matched 寫入時看過正確問題 | 64.90% | 51.06% |
| Matched 改問另一題 | 12.95% | 22.88% |
| 完整音訊 Raw | 62.38% | 81.00% |
| 既有四向量 Wide | 60.27% | 73.25% |
| 主要實驗 Diff，學完整音訊的分數變化 | 57.00% | 77.38% |
| 次要實驗 Lab，學人工答案 | **65.52%** | **76.06%** |
| Lab+Δ，人工答案再加分數變化 | 66.15% | 76.98% |

**五項條件**要求換題優於 Matched、原題退步不超過五個百分點、單題準確率高於一半，並且勝過只看文字與拿錯錄音。判定同時檢查重抽 50 對交換錄音和一併重抽六個種子的 95% 區間下限。所有四向量方法在寫入時都看不到問題，各自只用一份檔案、每題一次模型呼叫。

- **原訂主實驗只在 MiDashengLM 成立。** 在另外 472 段訓練錄音上固定問題、替換聲音，用同一個凍結模型提供 7,552 次完整音訊的分數。Diff 相對 Wide 的改變為 −3.27 [−7.08, +0.42] 和 +4.13 [+0.19, +8.21] 點。MiDashengLM 在只保留上傳者區隔最嚴格的 24 對錄音時，區間也包含零。
- **人工答案讓兩個模型都通過任務條件。** Lab 在相同的 472 段錄音上使用 1,888 個人工答案。相對 Wide 提高 +5.25 [+0.75, +9.73] 和 +2.81 [−1.35, +7.27] 點。只有 Qwen 能確定優於 Wide，且原題保留的下限為 −4.58 點，接近 −5 點門檻。MiDashengLM 仍比完整音訊低 4.94 點。
- **模仿得更像，能否答得更準？** 加入換錄音的分數差異後，兩個模型的差異預測誤差都降低了。但相對只用人工答案，成對答對率僅改變 +0.63 [−2.42, +3.52] 與 +0.92 [−2.50, +4.46] 點，無法確認它額外提高答對率。

[第 8 頁主表與第 17 頁對照](report.pdf) · [實驗沿革與限制](../../four_query/natural_study.md) · [完整計分](../../four_query/evidence/natural/results.json) · [獨立 NumPy 核對程式](../../four_query/natural_verify.py)

## 展示

下載四個檔案放在同一個資料夾，從 `speaker.html` 開始。中英文講稿各可列印一張 A4。兩份 PDF 可以單獨使用。`four.html` 可離線切換兩批錄音、模型、聲源組、首題、當前題、種子與選項順序。選好比較對象後，可以直接找改善與退步的例子。頁面從封存的 A/B 作答重算分數，沒有即時執行模型。

講稿連到兩個事後選出的 Qwen 例子。第 79 組固定一聲重擊，追問是否有電話聲。Fixed 兩次都說沒有，Wide 正確分辨了電話與鼓。第 75 組固定拉門聲，改問是否有餐具碰撞，Wide 兩次都說沒有，Fixed 正確區分了兩段。六次訓練與兩種選項順序都能重現這一得一失。解壓後可從 `four.html#phone` 和 `four.html#cutlery` 直接開啟。

保有本機兩批共 640 段測試混音時，可執行 `viewer.py --listen` 另建 `build/listen.html`，試聽兩段原始混音或只播放會改變的半段。這一頁以相對路徑讀取本機檔案。公開頁和兩種 ZIP 都不含錄音。

## 查證

| 頁面 | 要查的問題 | 依據 |
|---|---|---|
| 1–3 | 正確標籤如何教出相反的捷徑 | [配對干預](../../coupling/PROTOCOL.md) |
| 4–5 | 成對答對率的上界與不同儲存方式 | [推導](../../reuse/BOUNDS.md)與[四向量公式](four_method.tex) |
| 6 | 同一個檔案只改交給寫入器的問題 | [第一項研究](../../reuse/PROTOCOL.md) |
| 7–8 | 四個輸入位置的正式測試、遷移和限制 | [熟悉名稱](../../four_query/results.json)與[保留名稱](../../four_query/transfer.json) |
| 11–12 | 資料沿革、抽樣與證明 | [聲源清單](../../four_query/evidence/parents.json) |
| 13–15 | 編碼、額外模型與長讀取修復 | [舊方法完整資料](../../reuse/README.md) |
| 16 | 同樣訓練量、免訓練方法與計時 | [控制條件](../../four_query/PLAN.md)與[四個位置的合併比較](../../four_query/merging.json) |
| 17 | 人工提問與訓練對照 | [100 段新錄音](../../four_query/evidence/natural/results.json)、[80 段開發錄音](../../four_query/human.json)與[長讀取短答評估](../../reuse/reply_decision.json) |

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
bash "$v/build.sh" strict
taskset -c 0-3 python3 -B "$v/viewer.py"
taskset -c 0-3 python3 -B "$v/check_viewer.py"
taskset -c 0-3 python3 -B "$v/bundle.py" --check
```

The saved SHA-256 checksums use the release environment. Different TeX installations may produce a different PDF. Rebuild the published ZIPs before replacing the PDF files with a local build. For a new training run, see the [model and dataset requirements](../../four_query/README.md).

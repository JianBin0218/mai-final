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

### 自然錄音的限制

重新測試 80 段 Clotho-AQA 自然錄音。這裡以同段錄音上的兩道人類問題為一對，一題應答有，另一題應答沒有。Wide 在 Qwen 和 MiDashengLM 分別得到 63.28% 和 72.24%，都高於只看文字和拿錯錄音。只有 MiDashengLM 通過全部五項條件。Qwen 的原題差距為 −2.27 點，95% 區間下限 −7.32 點，沒達到 −5 點的要求。MiDashengLM 則比直接提供完整音訊低 12.45 點。它的免訓練四分段加權也通過五項條件。Wide 相對這個對照為 +2.40 點 [−1.35, 6.12]，尚無法確認額外改善。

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
| 17 | 真人問題與評分方式 | [自然錄音四向量測試](../../four_query/human.json)與[長讀取短答評估](../../reuse/reply_decision.json) |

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
bash "$v/build.sh" strict
taskset -c 0-3 python3 -B "$v/viewer.py"
taskset -c 0-3 python3 -B "$v/check_viewer.py"
taskset -c 0-3 python3 -B "$v/bundle.py" --check
```

The saved SHA-256 checksums use the release environment. Different TeX installations may produce a different PDF. Rebuild the published ZIPs before replacing the PDF files with a local build. For a new training run, see the [model and dataset requirements](../../four_query/README.md).

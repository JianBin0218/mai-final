# Voxtral 的第一題答案與換題聲音證據

這項探索性移植使用原有 ESC 與 DESED 的錄音，各 32 個來源組、128 段。Voxtral 在看過九模型結果後入選，先前的開發集完整音訊門檻未通過。三個 writer seed 為 17、23、41。每段錄音分別用兩個事件作為第一題，每種問法評估兩種選項排列。所有正確率平均兩個方向、兩個排列與三個 seed，區間以來源組為單位重抽 10,000 次。兩題指向不同事件，也包含答案恰好相同的錄音。

每筆記憶上限 24 KiB，等於四個寬度 3072 的 BF16 向量。第一個純量來自既有 writer 在第一題上的有號投影。重問原句時，讀出純量的正負號。換問另一個事件時，讀取同一份記憶裡的聲音。測試沒有用第二題的內容、事件標籤或 donor 選擇來寫入記憶。研究檔案用路徑來核對錄音身分，解答新題時只讀儲存的聲音內容。兩種聲音儲存法使用相同的純量。

- **聲學特徵**使用既有演算法，在 192 段 ESC 訓練錄音上擬合共享 PCA 基底，每段錄音存 64 組、每組 191 個係數。讀取時恢復為 64 個位置。另一個控制實驗把同一份還原結果平均成四個位置給 reader。共享的模型與基底另外儲存。
- **Opus** 使用既有的音訊壓縮設定，按錄音長度與實際檔案大小調整編碼，保留完整時長。純量、Ogg 標頭和聲音資料均計入上限。換題時需重新執行 Voxtral 的聲音編碼器。這個對照在看到特徵實驗的結果之後才指定。
- **聲音對調控制**使用同一來源組、同一對問題、第一題答案相同且第二題答案相反的另一段錄音。在聲音分支，兩筆記憶的問題完全相同，可以直接配對已儲存的 donor logits；第一題純量維持原樣。

[特徵實驗規格](protocol.txt) · [Opus 追加規格](opus_protocol.txt) · [特徵結果與逐組重抽區間](summary.json) · [Opus 結果與逐組重抽區間](opus_summary.json)

## 三個 seed 的結果

下表為單題正確率，最後一欄是在同一來源組內比較 Opus 與原 writer 的換題差距。四位置控制在 ESC、DESED 的換題正確率分別為 50.2% 與 49.6%。

| 資料 | 原 writer 原題 → 存答案座標 | 原 writer 換題 | 64 位置聲學特徵換題 | Opus 換題 | 完整音訊換題 | Opus 換題增益 [95% 區間] |
|---|---:|---:|---:|---:|---:|---:|
| ESC | 57.7% → 66.0% | 50.8% | 50.2% | 58.6% | 61.1% | +7.8 [+4.0, +11.7] 個百分點 |
| DESED | 58.5% → 70.8% | 49.9% | 50.4% | 68.4% | 69.5% | +18.5 [+14.4, +22.9] 個百分點 |

保留原錄音的 Opus 內容，相較於對調後的聲音，換題分別高 17.2 與 36.7 個百分點。Opus 在兩個資料集均達到追加實驗設定的四項實用門檻，64 位置特徵均未達到。補充對照將原 writer 兩種排列的有號分數先取平均，再直接快取答案。答案座標比這種快取的原題正確率高 7.0 [3.1, 10.9] 與 10.7 [6.5, 15.0] 個百分點。表中的完整音訊及原 writer 沿用相同測試錄音的既有輸出。Opus 換題需要再次使用聲音編碼器，本次沒有量測 Voxtral 延遲。

## 重現

從專案根目錄執行。GPU 指令使用專案既有的單卡鎖和空卡選擇器，讀取和寫入分別由獨立程序執行。CPU 程式使用同一個研究環境。分數檔與摘要存於本目錄，逐筆記憶與共用基底放在 final_event_k4/cache/voxtral_store。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
bash final_event_k4/repair/launch.sh 5 voxtral 17 panel split-store write
bash final_event_k4/repair/launch.sh 5 voxtral 17 panel split-store read
taskset -c 0-3 .venv/bin/python final_event_k4/model_panel/voxtral_store/opus.py
bash final_event_k4/repair/launch.sh 5 voxtral 17 panel split-store opus
taskset -c 0-3 .venv/bin/python final_event_k4/model_panel/voxtral_store/analyze.py
```

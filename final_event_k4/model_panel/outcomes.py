"""Render the verified behavior table and available independent follow-ups."""

from datetime import datetime
import json
import pandas as pd
from analyze_panel import PANEL, ROOT, NAMES


def render():
    comparison = json.loads((PANEL / "results.json").read_text())["ESC"]
    calibration = pd.read_csv(PANEL / "median_calibration.csv")
    axis_p = {
        **json.loads((ROOT / "decision_axis/summary.json").read_text()),
        **json.loads((PANEL / "axis/summary.json").read_text()),
    }
    rows = [
        "# 九個模型的環境音事件實驗",
        "",
        f"本表更新於 {datetime.now().astimezone().isoformat(timespec='minutes')}。",
        "",
        "K=4，seed 17、23、41。開發集是 32 組來源錄音；下表的 ESC 是另外保留的 32 組、128 段錄音。",
        "",
        "| 模型 | 原題成對正確率 | 換題成對正確率 | 超額重複（百分點） | ESC 因果干預相對假干預（百分點，95% 區間） |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, title in NAMES.items():
        w = comparison[title]["writer"]
        effect = "等待實驗及核對"
        if key in axis_p:
            x = axis_p[key]["domains"]["ESC"]["estimates"][
                "followup_transplant_minus_sham_toward"
            ]
            effect = f"{100 * x[0]:.1f} [{100 * x[1]:.1f}, {100 * x[2]:.1f}]"
        rows.append(
            f"| {title} | {100 * w['matched_pair']['estimate']:.1f}% | {100 * w['redirect_pair']['estimate']:.1f}% | {100 * w['repeat_minus_independent']['estimate']:.1f} | {effect} |"
        )
    rows += [
        "",
        "成對正確率要求同一個問題對兩段互補錄音都答對。超額重複扣除相同來源組、題目與選項排列下，獨立抽取錄音所預期的答案一致率。干預只沿訓練集擬合出的第一題答案方向移動，假干預沿正交方向移動相同距離。Phi、Voxtral、SALMONN、Granite、Ultravox 和 Gemma 3n 的因果干預是在看過行為結果後追加。",
        "",
        "## 完整音訊的 Yes/No 門檻校正",
        "",
        "使用開發集完整錄音的分數中位數，在 ESC 與 DESED 上固定同一個門檻。下列數字為測試單題正確率。",
        "",
        "| 模型 | ESC 原始 → 校正 | DESED 原始 → 校正 |",
        "|---|---:|---:|",
    ]
    for key, title in NAMES.items():
        cells = []
        for domain in ("ESC", "DESED"):
            d = calibration[
                (calibration.model == title)
                & (calibration.format == "literal")
                & (calibration.domain == domain)
                & (calibration.metric == "single")
            ]
            if d.empty:
                cells.append("等待實驗及核對")
            else:
                r = d.iloc[0]
                cells.append(f"{100 * r.raw:.1f}% → {100 * r.adjusted:.1f}%")
        rows.append("| " + " | ".join([title, *cells]) + " |")
    rows += [
        "",
        "[五個測試條件與各 seed](comparison.csv) · [開發集兩種格式](gates.csv) · [校正及信賴區間](median_calibration.csv) · [實驗與重現說明](README.md)",
        "",
    ]
    file = PANEL / "outcomes.md"
    temp = file.with_suffix(".part")
    temp.write_text("\n".join(rows))
    temp.replace(file)


if __name__ == "__main__":
    render()

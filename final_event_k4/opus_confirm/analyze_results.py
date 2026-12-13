"""Verify record identities and the complete crossed design before reporting."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("final_event_k4")
OUT = ROOT / "opus_confirm"
CACHE = ROOT / "cache/opus_confirm"
SEEDS = [17, 23, 41]
NAMES = {"qwen": "Qwen2-Audio", "dasheng": "MiDashengLM", "voxtral": "Voxtral"}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def interval(estimate, replicates):
    low, high = np.quantile(replicates, [0.025, 0.975])
    return {"value": float(estimate), "low": float(low), "high": float(high)}


def analysis(name, clips, streams, draws):
    folder = OUT / name
    write, pack, read = [
        json.loads((folder / (s + ".json")).read_text())
        for s in ("write", "pack", "read")
    ]
    assert all(
        m["manifest"] == digest(OUT / "manifest.json")
        and m["protocol"] == digest(OUT / "protocol.txt")
        for m in (write, pack, read)
    )
    assert read["scores"] == digest(folder / "scores.csv") and read["pack"] == digest(
        folder / "pack.json"
    )
    assert pack["write"] == digest(folder / "write.json") and pack["streams"] == digest(
        OUT / "streams.json"
    )
    frame = pd.read_csv(folder / "scores.csv", dtype={"id": str})
    keys = ["id", "arm", "question", "seed"]
    assert (
        not frame.duplicated(keys).any()
        and len(frame) == read["rows"] == len(clips) * 12
    )
    expected = pd.MultiIndex.from_product(
        [[c["id"] for c in clips], ["split", "pure"], ["original", "followup"], SEEDS],
        names=keys,
    )
    assert frame.set_index(keys).index.sort_values().equals(expected.sort_values())
    assert frame[["yes0", "yes1"]].isin([0, 1]).all().all()
    costs = ["cold_ms", "sequence_ms", "sequence_step_ms"]
    assert np.isfinite(frame[costs]).all().all() and frame[costs].gt(0).all().all()
    assert (
        frame.groupby(keys[:-1])[costs].nunique().eq(1).all().all()
        and read["measured_seed"] == 17
    )
    common = frame[(frame.arm == "pure") | (frame.question == "followup")]
    assert common.groupby(keys[:-1])[["yes0", "yes1"]].nunique().eq(1).all().all()
    meta = pd.DataFrame(clips).set_index("id")
    assert frame.group.eq(frame.id.map(meta.group)).all()
    for q, b in [("original", "old"), ("followup", "new")]:
        d = frame[frame.question == q]
        assert d.truth.eq(d.id.map(meta[b])).all()
    sizes = {}
    lookup = frame.set_index(keys)
    for c in clips:
        cid = c["id"]
        lengths = {}
        for arm in ("pure", "split"):
            p = CACHE / "streams" / f"{cid}-{arm}.ogg"
            assert digest(p) == streams[cid][arm]["sha256"]
            lengths[arm] = p.stat().st_size + (
                len(c["writer"].encode()) + 3 if arm == "split" else 0
            )
            assert 0 < lengths[arm] <= 24576
        if streams[cid]["pure"]["pcm"] == streams[cid]["split"]["pcm"]:
            for seed in SEEDS:
                indices = [(cid, a, "followup", seed) for a in ("split", "pure")]
                assert lookup.loc[indices, ["yes0", "yes1"]].nunique().eq(1).all()
        for seed in SEEDS:
            record = CACHE / name / f"{cid}-{seed}.bin"
            assert digest(record) == pack["records"][cid][str(seed)]
            data = record.read_bytes()
            assert data[:2].hex() == write["coordinates"][cid][str(seed)]
            assert (
                data[2 : 3 + len(c["writer"].encode())] == c["writer"].encode() + b"\0"
            )
            assert len(data) == lengths["split"]
        sizes[cid] = lengths
    assert all(r.bytes == sizes[r.id][r.arm] for r in frame.itertuples())
    frame["accuracy"] = (
        frame.yes0.eq(frame.truth).astype(float) + frame.yes1.eq(frame.truth)
    ) / 2
    byseed = frame.groupby(["arm", "question", "seed"]).accuracy.mean().unstack("arm")
    byseed["gain"] = byseed.split - byseed.pure
    byseed.to_csv(folder / "by_seed.csv")
    acc = {}
    for q, items in frame.groupby("question"):
        props = items.groupby(["group", "arm"]).accuracy.mean().unstack("arm")
        assert props.shape == (48, 2)
        props["difference"] = props.split - props.pure
        acc[q] = {
            k: interval(v.mean(), v.to_numpy()[draws].mean(axis=1))
            for k, v in props.items()
        }
    # For each resample retain all four clips in every selected quartet.
    timed = (
        frame[frame.seed == 17]
        .set_index(["group", "id", "question", "arm"])
        .sort_index()
    )
    latency = {}
    for measure, q, field in [
        ("original", "original", "cold_ms"),
        ("followup", "followup", "cold_ms"),
        ("sequence", "original", "sequence_ms"),
        ("second_with_cache", "followup", "sequence_step_ms"),
    ]:
        values = timed.xs(q, level="question")[field].unstack("arm")
        assert values.shape == (192, 2) and values.groupby(level=0).size().eq(4).all()
        values["difference"] = values.split - values.pure
        latency[measure] = {}
        for key, data in values.items():
            mat = data.to_numpy().reshape(48, 4)
            boot = np.concatenate(
                [np.median(mat[ix], axis=(1, 2)) for ix in np.array_split(draws, 10)]
            )
            latency[measure][key] = interval(np.median(mat), boot)
    passed = (
        all(acc[q]["difference"]["low"] > -0.05 for q in acc)
        and latency["original"]["difference"]["value"] < 0
    )
    return {
        "accuracy": acc,
        "latency_ms": latency,
        "passed": bool(passed),
        "gpu": read["gpu"],
        "physical_gpu": read["physical_gpu"],
    }


def report(results, clips, streams):
    def pct(v):
        return f"{v * 100:.1f}"

    def contrast(v):
        return (
            f"{v['value'] * 100:+.1f} [{v['low'] * 100:+.1f}, {v['high'] * 100:+.1f}]"
        )

    lines = [
        "# 固定 24 KiB 的新錄音驗證",
        "",
        "48 個來源組，共 192 位上傳者、192 段 FSD50K 自然錄音。每組包含兩題真值的四種組合，原題 13 種事件，換題 16 種。準確率平均兩個選項排列及三個固定 writer seed，每次聲學讀取同批計算兩個排列。區間使用 10,000 次來源組成對 bootstrap。差值均為答案座標＋Opus 減去純 Opus。",
        "",
        "| 模型 | 問題 | 純 Opus (%) | 座標＋Opus (%) | 差值 [95% 區間]（百分點） |",
        "|---|---|---:|---:|---:|",
    ]
    for n, b in results.items():
        for q, label in [("original", "原題"), ("followup", "換題")]:
            a = b["accuracy"][q]
            lines.append(
                f"| {NAMES[n]} | {label} | {pct(a['pure']['value'])} | {pct(a['split']['value'])} | {contrast(a['difference'])} |"
            )
    lines += [
        "",
        "| 模型 | 讀取條件 | 純 Opus 中位數 (ms) | 座標＋Opus 中位數 (ms) | 成對差中位數 [95% 區間] (ms) |",
        "|---|---|---:|---:|---:|",
    ]
    for n, b in results.items():
        for q, label in [
            ("original", "原題，無特徵快取"),
            ("followup", "換題，無特徵快取"),
            ("second_with_cache", "先答原題後換題，可快取"),
            ("sequence", "原題＋換題，兩次讀取合計，可快取"),
        ]:
            t = b["latency_ms"][q]
            d = t["difference"]
            lines.append(
                f"| {NAMES[n]} | {label} | {t['pure']['value']:.4f} | {t['split']['value']:.4f} | {d['value']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}] |"
            )
    load_path = OUT / "gpu_load.csv"
    if load_path.exists():
        samples = pd.read_csv(load_path)
        lines += [
            "",
            "計時在可共用的單卡工作站進行。兩種方法在同一張卡交錯測量，毫秒數會受同卡工作影響。每五秒採樣的使用率涵蓋整張卡及讀取程序的載入、熱身和重試，含本研究與其他程序。[GPU 負載紀錄](gpu_load.csv)",
        ]
        for name in results:
            values = samples.loc[
                (samples.model == name) & (samples.stage == "read"), "utilization_pct"
            ]
            if len(values):
                lines.append(
                    f"- {NAMES[name]} 讀取階段有 {len(values)} 筆負載樣本，使用率中位數 {values.median():g}%。"
                )
    lines += ["", "## 儲存與判定", ""]
    same = sum(
        streams[c["id"]]["pure"]["sha256"] == streams[c["id"]]["split"]["sha256"]
        for c in clips
    )
    lines.append(
        f"兩種方法在 {same}/{len(clips)} 段錄音使用位元完全相同的 Opus 串流。共同上限包含完整 Ogg 標頭；混合方法另外支付兩位元組座標、UTF-8 原題及終止字元。"
    )
    for arm, label in [("split", "座標＋Opus"), ("pure", "純 Opus")]:
        sizes = [
            streams[c["id"]][arm]["bytes"]
            + (3 + len(c["writer"].encode()) if arm == "split" else 0)
            for c in clips
        ]
        lines.append(
            f"{label} 實際位元組數最小／中位／最大為 {min(sizes)}／{np.median(sizes):g}／{max(sizes)}。"
        )
    lines += [
        "",
        "預先設定的實用門檻要求原題、換題的準確率差之 95% 下界均高於 −5 個百分點，且原題讀取的成對中位時間縮短。",
    ]
    for n, b in results.items():
        lines.append(
            f"- {NAMES[n]} {'通過' if b['passed'] else '未通過'}，裝置為 {b['gpu']}。"
        )
    lines += [
        "",
        "計時時記憶已在主機 RAM、模型和提示模板已熱身。每次讀取含兩個排列，GPU 同步並取回答案。原題完全相同時混合方法在 CPU 讀取 BF16 正負號；另問一個事件時從封包解碼、執行音訊編碼器及 reader。序列條件允許各方法保留自己剛算出的聲學特徵。計時排除建檔、磁碟讀取與模型載入；混合方法建檔需先執行 writer，這份表僅衡量讀取。",
        "",
        "資料選取時發現 9.5 秒上限不足以提供 48 組獨立錄音，於下載與計分前將上限調為 18 秒。研究排除已知專案來源與先前三個 FSD 樣本的上傳者。基礎模型預訓練成員未知。未標註事件按不存在計分，研究僅測原句重問及不同事件的二元問句。",
        "",
        "[事前規格](protocol.txt) · [資料名單](manifest.json) · [完整估計與區間](summary.json) · [重現指令](run.sh)",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


def main():
    clips = json.loads((OUT / "manifest.json").read_text())
    streams = json.loads((OUT / "streams.json").read_text())
    selection = json.loads((OUT / "selection.json").read_text())
    assert selection["protocol"] == digest(OUT / "protocol.txt") and selection[
        "manifest"
    ] == digest(OUT / "manifest.json")
    assert (
        len({c["uploader"] for c in clips})
        == len({c["sha256"] for c in clips})
        == len(clips)
        == 192
    )
    assert {c["id"] for c in clips} == set(streams)
    assert all(
        {(c["old"], c["new"]) for c in clips if c["group"] == g}
        == {(0, 0), (1, 0), (0, 1), (1, 1)}
        for g in range(48)
    )
    draws = np.random.default_rng(20261219).integers(48, size=(10000, 48))
    results = {name: analysis(name, clips, streams, draws) for name in NAMES}
    (OUT / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    report(results, clips, streams)


if __name__ == "__main__":
    main()

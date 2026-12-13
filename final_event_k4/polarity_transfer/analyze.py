"""Replay fixed policies and bootstrap videos, keeping repeated prompts and seeds together."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from forms import NOUN, OUT, ROOT, polarity, script

MODELS = {"voxtral": "Voxtral", "qwen": "Qwen2-Audio", "dasheng": "MiDashengLM"}
SEEDS = (17, 23, 41)
ARMS = (
    "pure",
    "axis/exact",
    "axis/semantic",
    "axis/polarity",
    "direct/polarity",
    "axis/oracle",
)
BASE = "axis/semantic"
TEST = "axis/polarity"


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ci(v):
    a = np.array(v, dtype=float)
    ix = np.random.default_rng(20261222).integers(len(a), size=(10000, len(a)))
    vals = a[ix].mean(axis=1)
    return {
        "mean": float(a.mean()),
        "low": float(np.quantile(vals, 0.025)),
        "high": float(np.quantile(vals, 0.975)),
    }


def replay(name, clips, stems, verify_packets):
    f = OUT / name
    audit = load(f / "audit.json")
    assert all(sha(Path(p)) == digest for p, digest in audit["hashes"].items())
    heads = pd.read_csv(f / "headers.csv", dtype={"id": str, "header": str}).set_index(
        ["id", "seed", "arm"], verify_integrity=True
    )
    acoustic = (
        pd.read_csv(f / "acoustic.csv", dtype={"id": str})
        .set_index(["id", "query"], verify_integrity=True)
        .to_dict("index")
    )
    routing = load(f / "routes.json")
    routes = {(r["source"], r["query"]): r for r in routing}
    assert len(routes) == len(routing)
    scores = []
    all_queries = set()
    all_pairs = set()
    all_headers = set()
    streams = load(OUT / "streams.json")
    for c in clips:
        cid, source = c["id"], c["writer"]
        tail = None
        prefix = source.encode() + b"\0"
        assert streams[cid]["pure"]["bytes"] <= 24576
        assert streams[cid]["split"]["bytes"] + len(prefix) + 2 <= 24576
        if verify_packets:
            for tag in ("pure", "split"):
                blob = (
                    ROOT / "cache/opus_confirm/streams" / (cid + "-" + tag + ".ogg")
                ).read_bytes()
                assert len(blob) == streams[cid][tag]["bytes"]
                assert hashlib.sha256(blob).hexdigest() == streams[cid][tag]["sha256"]
                if tag == "split":
                    tail = prefix + blob
        bits = {}
        for seed in SEEDS:
            for arm in ("axis", "direct"):
                key = (cid, seed, arm)
                all_headers.add(key)
                row = heads.loc[key]
                raw = bytes.fromhex(row.header)
                assert len(raw) == 2
                if tail is not None:
                    assert hashlib.sha256(raw + tail).hexdigest() == row.sha256
                margin = struct.unpack("<f", b"\0\0" + raw)[0]
                assert np.isfinite(margin) and int(margin > 0) == row.yes
                bits[seed, arm] = int(row.yes)
        for target in NOUN:
            if target == c["wlabel"]:
                continue
            for i, (kind, label, (q, gold, invert)) in enumerate(
                script(c, target, stems)
            ):
                all_queries.add((cid, q))
                all_pairs.add((source, q))
                a = acoustic[cid, q]
                pos = int(label in c["labels"])
                truth = pos ^ invert
                r = routes[source, q]
                sem, pol = r["semantic"], r["polarity"]
                assert pol == polarity(q, sem) and (pol == sem or pol == "audio")
                branches = {
                    "exact": "same" if q == source else "audio",
                    "semantic": sem,
                    "polarity": pol,
                    "oracle": gold,
                    "known_polarity": sem if (sem == "opposite") == invert else "audio",
                }
                for seed in SEEDS:
                    d = dict(
                        id=cid,
                        video=c["video"],
                        seed=seed,
                        kind=kind,
                        label=label,
                        target=target,
                        old=c["wlabel"],
                        truth=truth,
                        present=pos,
                        gold=gold,
                        source=source,
                        query=q,
                        semantic=sem,
                        polarity=pol,
                        section="main" if i < 7 else "stress",
                    )
                    for plan in (*ARMS, "axis/known_polarity"):
                        arm, _, policy = plan.partition("/")
                        branch = "audio" if arm == "pure" else branches[policy]
                        if branch == "audio":
                            key = "pure" if arm == "pure" else "split"
                            val = (
                                int(a[key + "0"] == truth) + int(a[key + "1"] == truth)
                            ) / 2
                        else:
                            val = int(
                                (bits[seed, arm] ^ int(branch == "opposite")) == truth
                            )
                        d[plan] = val
                    scores.append(d)
    assert (
        set(acoustic) == all_queries
        and set(routes) == all_pairs
        and set(heads.index) == all_headers
    )
    df = pd.DataFrame(scores)
    assert len(df) == len(clips) * 8 * 11 * 3
    return df, audit["gpu"]


def analyze(name, clips, stems, verify_packets=True):
    d, gpu = replay(name, clips, stems, verify_packets)
    f = OUT / name
    summary = {"physical_gpu": gpu}
    for scope in ("main", "stress"):
        part = d[d.section == scope]
        byvideo = part.groupby("video")[list(ARMS)].mean()
        results = {key: ci(byvideo[key]) for key in ARMS}
        for right in [BASE, "axis/exact", "pure", "direct/polarity", "axis/oracle"]:
            results[TEST + " minus " + right] = ci(byvideo[TEST] - byvideo[right])
        results["polarity_minus_semantic_by_seed"] = {
            int(s): ci((g[TEST] - g[BASE]).groupby(g.video).mean())
            for s, g in part.groupby("seed")
        }
        # Route frequencies use distinct question pairs, plus a workload-weighted audio-call fraction.
        pairs = part[
            ["source", "query", "gold", "semantic", "polarity"]
        ].drop_duplicates()
        assert not pairs.duplicated(["source", "query"]).any()
        counts = {}
        for key in ("semantic", "polarity"):
            new = pairs[pairs.gold == "audio"]
            related = pairs[(pairs.gold != "audio") & (pairs.source != pairs["query"])]
            counts[key] = dict(
                independent_pairs=len(new),
                false_reuse=int((new[key] != "audio").sum()),
                related_pairs=len(related),
                correct_reuse=int((related[key] == related.gold).sum()),
                audio_fraction=float((part[key] == "audio").mean()),
            )
        results["routing"] = counts
        diagnostic = part.groupby("video")["axis/known_polarity"].mean()
        results["axis/known_polarity"] = ci(diagnostic)
        results["known_polarity minus lexical"] = ci(diagnostic - byvideo[TEST])
        if scope == "main":
            assert np.allclose(diagnostic, byvideo[TEST])
        summary[scope] = results
    summary["by_kind"] = {}
    for kind, part in d.groupby("kind"):
        means = part.groupby("video")[list(ARMS)].mean()
        summary["by_kind"][kind] = {arm: float(means[arm].mean()) for arm in ARMS}
        summary["by_kind"][kind]["effect"] = ci(means[TEST] - means[BASE])
    original = d[d.kind == "exact"].drop_duplicates(["id", "seed"])
    summary["original"] = {
        arm: ci(original.groupby("video")[arm].mean())
        for arm in ("pure", "axis/exact", "direct/polarity")
    }
    summary["original"]["axis minus direct"] = ci(
        (original["axis/exact"] - original["direct/polarity"])
        .groupby(original.video)
        .mean()
    )
    d.groupby(["section", "kind", "seed"])[list(ARMS)].mean().to_csv(
        f / "by_form_seed.csv"
    )
    d.groupby(["section", "video"])[list(ARMS)].mean().to_csv(f / "by_video.csv")
    new = d[d.kind == "new"]
    macro = []
    for label, g in new.groupby("target"):
        support = g.drop_duplicates("id").present.value_counts()
        for arm in ARMS:
            recall = g[g.present == 1][arm].mean()
            spec = g[g.present == 0][arm].mean()
            macro.append(
                dict(
                    label=label,
                    arm=arm,
                    positive=int(support[1]),
                    negative=int(support[0]),
                    sensitivity=recall,
                    specificity=spec,
                    balanced_accuracy=(recall + spec) / 2,
                )
            )
    macro = pd.DataFrame(macro)
    macro.to_csv(f / "new_by_event.csv", index=False)
    summary["canonical_independent_macro"] = (
        macro.groupby("arm")[["sensitivity", "specificity", "balanced_accuracy"]]
        .mean()
        .to_dict("index")
    )
    return summary


def pp(z):
    return f"{z['mean'] * 100:+.1f} [{z['low'] * 100:+.1f}, {z['high'] * 100:+.1f}]"


def val(x):
    return f"{100 * x:.1f}"


def report(result, clips):
    lines = [
        "# 固定極性規則的跨資料集驗證",
        "",
        f"{len(clips)} 段十秒真實 DESED 居家錄音，每段出自不同影片。九種非語音事件，各段用一種事件寫入後詢問其餘八種。K=4，seed 17、23、41，兩種選項排列。每筆最多 24 KiB。下列數值是正確率（%），差以百分點及逐影片配對 95% bootstrap 區間表示。",
        "",
        "## 七輪主結果",
        "",
        "|模型|純 Opus|座標精確|座標舊路由|座標極性|直接答案極性|座標理想路由|座標極性減舊路由 [95% CI]|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n, r in result.items():
        a = r["main"]
        lines.append(
            "|"
            + "|".join(
                [MODELS[n]]
                + [val(a[k]["mean"]) for k in ARMS]
                + [pp(a[TEST + " minus " + BASE])]
            )
            + "|"
        )
    lines += [
        "",
        "每段錄音內先平均八個七輪腳本、三個 seed 與兩個排列，再平均影片。分母反映實際事件出現率。理想路由以已知問句關係選擇路徑。正確率和路由比例由實際聲學與表頭輸出重播，未測延遲。",
        "",
        "|模型|主差異 seed 17 / 23 / 41 (pp)|舊 → 極性，獨立問題誤用 / 不同配對|相關非原句正確重用 / 不同配對|回到聲音比例 %|",
        "|---|---:|---:|---:|---:|",
    ]
    for n, r in result.items():
        a = r["main"]
        s, p = [a["routing"][k] for k in ("semantic", "polarity")]
        seeds = " / ".join(
            f"{v['mean'] * 100:+.1f}"
            for v in a["polarity_minus_semantic_by_seed"].values()
        )
        lines.append(
            f"|{MODELS[n]}|{seeds}|{s['false_reuse']} → {p['false_reuse']} / {s['independent_pairs']}|{s['correct_reuse']} → {p['correct_reuse']} / {s['related_pairs']}|{val(s['audio_fraction'])} → {val(p['audio_fraction'])}|"
        )
    lines += [
        "",
        "## 換事件後的辨識力",
        "",
        "只計肯定形式的新事件原句。每類各算有出現時的敏感度及未出現時的特異度，再等權平均九類。各欄依序為舊路由 → 極性，最後一欄是純 Opus 的平衡正確率。",
        "",
        "|模型|敏感度|特異度|平衡正確率|純 Opus|",
        "|---|---:|---:|---:|---:|",
    ]
    for n, r in result.items():
        a = r["canonical_independent_macro"]
        lines.append(
            "|"
            + "|".join(
                [MODELS[n]]
                + [
                    val(a[BASE][k]) + " → " + val(a[TEST][k])
                    for k in ("sensitivity", "specificity", "balanced_accuracy")
                ]
                + [val(a["pure"]["balanced_accuracy"])]
            )
            + "|"
        )
    lines += [
        "",
        "## 原題與否定詞壓力測試",
        "",
        "原題使用相同 writer 和 Opus 比較座標與直接快取。壓力測試分別詢問帶有旁支否定的肯定問題，以及以 missing 表示缺席的否定問題。兩種形式同時用於原事件和新事件。",
        "",
        "|模型|原題 純 / 直接 / 座標|座標減直接 [95% CI]|壓力題 舊 / 極性 / 精確 / 純|壓力題極性減舊 [95% CI]|",
        "|---|---:|---:|---:|---:|",
    ]
    for n, r in result.items():
        a = r["original"]
        b = r["stress"]
        orig = " / ".join(
            val(a[k]["mean"]) for k in ("pure", "direct/polarity", "axis/exact")
        )
        stress = " / ".join(
            val(b[k]["mean"]) for k in (BASE, TEST, "axis/exact", "pure")
        )
        lines.append(
            f"|{MODELS[n]}|{orig}|{pp(a['axis minus direct'])}|{stress}|{pp(b[TEST + ' minus ' + BASE])}|"
        )
    lines += [
        "",
        "|壓力題形式|Voxtral 舊 → 極性|Qwen2-Audio 舊 → 極性|MiDashengLM 舊 → 極性|",
        "|---|---:|---:|---:|",
    ]
    for k, title in [
        ("old_incidental", "原事件、附帶否定"),
        ("new_incidental", "獨立事件、附帶否定"),
        ("old_missing", "原事件、missing"),
        ("new_missing", "獨立事件、missing"),
    ]:
        vals = []
        for m in MODELS:
            a = result[m]["by_kind"][k]
            vals.append(val(a[BASE]) + " → " + val(a[TEST]))
        lines.append("|" + "|".join([title] + vals) + "|")
    lines += [
        "",
        "### 探索性診斷",
        "",
        "只把詞表判出的肯定／否定改成題目實際所問的肯定／否定，保留同一個模型判定的事件關係。這個對照使用預先編好的問句標記。",
        "",
        "|模型|壓力題詞表 %|壓力題已知語意極性 %|兩者配對差 [95% CI]|",
        "|---|---:|---:|---:|",
    ]
    for m, r in result.items():
        b = r["stress"]
        lines.append(
            f"|{MODELS[m]}|{val(b[TEST]['mean'])}|{val(b['axis/known_polarity']['mean'])}|{pp(b['known_polarity minus lexical'])}|"
        )
    lines += [
        "",
        "各非語音類別的獨立正例、負例與辨識率見各模型的 new_by_event.csv。影片為抽樣單位。語音可能出現在背景中，同一錄音與問句在多個 seed 或腳本中的重用不增加獨立樣本數。這次沒有測自由對話、負向 writer 問句或基礎模型預訓練資料重疊。",
        "",
        "從專案根目錄執行 `python final_event_k4/polarity_transfer/analyze.py --predictions-only` 即可用已保存的輸出重算統計。省略該旗標會一併逐位元組驗證本地 Opus 封包。重跑 backbone 需要專案既有模型、音訊與快取。",
        "",
        "[三批資料的成對差與區間圖](cohorts.pdf) · [製圖數值](cohorts.csv) · [固定協定](protocol.txt) · [原始來源與雜湊](sources.json) · [完整統計](summary.json) · [單卡重現](run.sh)",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    clips = load(OUT / "manifest.json")
    source = load(OUT / "sources.json")
    for k, file in [
        ("protocol", "protocol.txt"),
        ("forms", "forms.py"),
        ("manifest", "manifest.json"),
    ]:
        assert source[k] == sha(OUT / file)
    assert len(clips) == len({c["video"] for c in clips}) and not set(
        source["excluded_videos"]
    ) & {c["video"] for c in clips}
    assert len({c["sha256"] for c in clips}) == len(clips)
    stems = load(OUT / "stems.json")
    assert set(NOUN) == set(stems)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions-only",
        action="store_true",
        help="Recompute outcomes from hash-checked scores and headers without loading the cached Opus bytes.",
    )
    args = parser.parse_args()
    result = {n: analyze(n, clips, stems, not args.predictions_only) for n in MODELS}
    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    report(result, clips)

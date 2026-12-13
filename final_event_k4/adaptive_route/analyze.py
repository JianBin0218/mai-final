"""Audit packet identity, decision replay, timing and within-quartet contrasts."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import pandas as pd
from routing import Router
from tasks import ROOT, OUT, prompts

MODELS = {"voxtral": "Voxtral", "qwen": "Qwen2-Audio", "dasheng": "MiDashengLM"}
ARMS = ["adaptive", "polarity", "listen", "relation_only"]
SEEDS = [17, 23, 41]


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def interval(vals):
    values = np.asarray(vals, dtype=float)
    ix = np.random.default_rng(20261223).integers(
        len(values), size=(10000, len(values))
    )
    low, high = np.quantile(values[ix].mean(1), [0.025, 0.975])
    return dict(mean=float(values.mean()), low=float(low), high=float(high))


def sources(clips):
    assert read(OUT / "selection.json")["manifest"] == digest(OUT / "manifest.json")
    assert (
        len({c["uploader"] for c in clips})
        == len({c["sha256"] for c in clips})
        == len(clips)
    )
    groups = {}
    for c in clips:
        groups.setdefault(c["group"], []).append(c)
    assert all(
        {(c["old"], c["new"]) for c in g} == {(1, 0), (1, 1), (0, 0), (0, 1)}
        and len(g) == 4
        for g in groups.values()
    )
    newqueries = {q for c in clips for _, _, q, _ in prompts(c)}
    old_fsd = []
    for name in (
        "confirm",
        "read_length",
        "split_store",
        "opus_confirm",
        "route_replication",
    ):
        prior = read(ROOT / name / "manifest.json")
        old_fsd += prior if isinstance(prior, list) else prior["dev"] + prior["test"]
    for field in ("id", "sha256", "uploader"):
        assert {c[field] for c in clips}.isdisjoint(c[field] for c in old_fsd)
    for folder in ("route_replication", "polarity_transfer", "opus_dialog"):
        known = {r["query"] for r in read(ROOT / folder / "qwen/routes.json")}
        assert newqueries.isdisjoint(known)
    return dict(
        clips=len(clips),
        quartets=len(groups),
        unique_queries=len(newqueries),
        writer_classes=len({c["wlabel"] for c in clips}),
        target_classes=len({c["tlabel"] for c in clips}),
    )


def analyze(name, clips, weights, verify_packets=True):
    folder = OUT / name
    audit = read(folder / "audit.json")
    assert all(digest(Path(k)) == v for k, v in audit["hashes"].items())
    router = Router(weights, name)
    scores = pd.read_csv(folder / "scores.csv", dtype={"id": str})
    t = pd.read_csv(folder / "timing.csv", dtype={"id": str})
    assert (
        len(scores) == len(clips) * 8 * 3 * 4
        and not scores.duplicated(["id", "turn", "seed", "arm"]).any()
    )
    assert (
        len(t) == len(clips) * 8 * 7
        and not t.duplicated(["id", "mode", "turn", "arm"]).any()
    )
    assert np.isfinite(t.ms).all() and (t.ms >= 0).all()
    assert set(scores.arm) == set(ARMS) and set(scores.seed) == set(SEEDS)
    heads = pd.read_csv(
        folder / "headers.csv", dtype={"id": str, "header": str}
    ).set_index(["id", "seed"], verify_integrity=True)
    assert len(heads) == len(clips) * 3
    scored = scores.set_index(
        ["id", "turn", "seed", "arm"], verify_integrity=True
    ).to_dict("index")
    timed = t.set_index(["id", "mode", "turn", "arm"], verify_integrity=True).to_dict(
        "index"
    )
    streams = read(OUT / "streams.json")
    group_by_id = {}
    for c in clips:
        cid = c["id"]
        group_by_id[cid] = c["group"]
        prefix = c["writer"].encode() + b"\0"
        expected = streams[cid]["split"]
        assert expected["bytes"] + len(prefix) + 2 <= 24576
        blob = None
        if verify_packets:
            blob = (
                ROOT / "cache/opus_confirm/streams" / (cid + "-split.ogg")
            ).read_bytes()
            assert (
                len(blob) == expected["bytes"]
                and hashlib.sha256(blob).hexdigest() == expected["sha256"]
            )
        margins = {}
        for seed in SEEDS:
            h = heads.loc[cid, seed]
            raw = bytes.fromhex(h.header)
            assert len(raw) == 2
            if blob is not None:
                assert (
                    hashlib.sha256(raw + prefix + blob).hexdigest() == h.packet_sha256
                )
            margins[seed] = struct.unpack("<f", b"\0\0" + raw)[0]
        for turn, (role, form, q, inv) in enumerate(prompts(c)):
            acoustic = timed[cid, "cold", turn, "listen"]
            for seed, v in margins.items():
                adaptive, rel, gain = router.decide(c["writer"], q, v, seed)
                branches = {
                    "listen": "audio",
                    "adaptive": adaptive,
                    "relation_only": rel,
                    "polarity": timed[cid, "cold", turn, "polarity"]["branch"],
                }
                for arm, b in branches.items():
                    r = scored[cid, turn, seed, arm]
                    assert (
                        r["role"],
                        r["form"],
                        r["group"],
                        r["truth"],
                        r["branch"],
                    ) == (role, form, c["group"], c[role] ^ inv, b)
                    assert np.isclose(r["estimated_gain"], gain)
                    pred = [
                        acoustic[k]
                        if b == "audio"
                        else int((v > 0) ^ (b == "opposite"))
                        for k in ("yes0", "yes1")
                    ]
                    assert pred == [r["yes0"], r["yes1"]]
                    if seed == 17 and arm != "relation_only":
                        for mode in ("cold", "session"):
                            l = timed[cid, mode, turn, arm]
                            assert [l["yes0"], l["yes1"], l["branch"]] == [*pred, b]
            cached = timed[cid, "session", turn, "memoized_polarity"]
            assert all(
                cached[k] == timed[cid, "cold", turn, "polarity"][k]
                for k in ("yes0", "yes1", "branch")
            )
    scores["correct"] = (
        (scores.yes0 == scores.truth).astype(float)
        + (scores.yes1 == scores.truth).astype(float)
    ) / 2
    scores["relisten"] = scores.branch == "audio"
    scores.groupby(["role", "form", "seed", "arm"])[
        ["correct", "relisten"]
    ].mean().to_csv(folder / "by_form_seed.csv")
    scores.groupby(["group", "arm"])[["correct", "relisten"]].mean().to_csv(
        folder / "by_group.csv"
    )
    t["group"] = t.id.map(group_by_id)
    t["relisten"] = t.branch == "audio"
    assert (t[t["mode"] == "cold"].encoded == t[t["mode"] == "cold"].relisten).all()
    ses = t[t["mode"] == "session"].groupby(["id", "arm"])
    assert (ses.encoded.sum() == ses.relisten.any()).all()
    result = {"physical_gpu": audit["gpus"], "accuracy": {}, "timing": {}}
    for label, part in (
        [
            ("all", scores),
            ("old", scores[scores.role == "old"]),
            ("new", scores[scores.role == "new"]),
        ]
        + [(str(s), scores[scores.seed == s]) for s in SEEDS]
        + list(scores.groupby("form"))
    ):
        groups = part.groupby(["group", "arm"]).correct.mean().unstack()
        result["accuracy"][label] = {k: interval(groups[k]) for k in ARMS}
        for k in ("listen", "polarity", "relation_only"):
            result["accuracy"][label]["adaptive minus " + k] = interval(
                groups.adaptive - groups[k]
            )
    for mode, part in t.groupby("mode"):
        groups = part.groupby(["group", "arm"]).ms.mean().unstack()
        stats = {}
        for k, g in part.groupby("arm"):
            stats[k] = dict(
                ms=interval(groups[k]),
                p50=float(g.ms.median()),
                p95=float(g.ms.quantile(0.95)),
                relisten=float(g.relisten.mean()),
                encode_fraction=float(g.encoded.mean()),
            )
        for k in groups.columns:
            if k != "adaptive":
                stats["adaptive minus " + k] = interval(groups.adaptive - groups[k])
        result["timing"][mode] = stats
    # Conditional outcome check for the second stage; denominators differ by decision.
    indexed = scores.set_index(["id", "turn", "seed", "arm"])
    acc = indexed.correct.unstack()
    actions = indexed.branch.unstack()
    considered = actions.relation_only.ne("audio")
    diagnostic = {}
    for label, selected in (
        ("accepted", considered & actions.adaptive.ne("audio")),
        ("vetoed", considered & actions.adaptive.eq("audio")),
    ):
        part = acc.loc[selected]
        diagnostic[label] = dict(
            decisions=len(part),
            fraction_of_all=len(part) / len(acc),
            header_minus_audio=float((part.relation_only - part.listen).mean())
            if len(part)
            else None,
        )
    result["advantage_check"] = diagnostic
    result["route_by_role"] = (
        scores.groupby(["arm", "role"]).relisten.mean().unstack().to_dict("index")
    )
    result["route_by_seed"] = (
        scores.groupby(["seed", "arm"]).relisten.mean().unstack().to_dict("index")
    )
    return result


def pct(z):
    return f"{100 * z:.1f}"


def contrast(v, scale=100):
    m, lo, hi = [scale * v[k] for k in ("mean", "low", "high")]
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def report(res, info):
    lines = [
        "# 逐題決定沿用或重聽",
        "",
        f"{info['clips']} 段新的 FSD50K 自然錄音、同數量不同上傳者、{info['quartets']} 個來源組。{info['writer_classes']} 種 writer 事件與 {info['target_classes']} 種換題事件。每段八題、四種新英文句型，{info['unique_queries']} 個不同的新問句。每個來源組的兩個事件有無獨立且均衡。K=4，24 KiB 以內；三組方法讀同一份 Opus。主正確率平均三個 seed 與兩個選項排列，95% 區間重抽來源組 10,000 次。",
        "",
        "路由先從兩句文字的詞彙相似度與否定線索估計同義、相反、獨立三種關係。只有同義或相反的機率達 0.55 才考慮沿用。第二步結合模型、原答案正負、座標強度和方向，預測沿用相對重聽的正確率差；預測非負時才讀表頭。兩步都在 CPU 上執行，無需解碼音訊。關係與讀取優劣的訓練都限於舊的 76 段 FSD50K 和 147 段 DESED。後者回歸的訓練特徵來自按原題分組的四折關係預測。測試上的新問法為研究者撰寫的固定模板。",
        "",
        "## 正確率",
        "",
        "|模型|逐題路由 %|原極性規則 %|直接重聽 %|逐題減極性，百分點 [95% CI]|逐題減重聽，百分點 [95% CI]|只用關係判斷 %|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in res.items():
        a = r["accuracy"]["all"]
        lines.append(
            "|"
            + "|".join(
                [MODELS[name]]
                + [pct(a[k]["mean"]) for k in ("adaptive", "polarity", "listen")]
                + [
                    contrast(a["adaptive minus polarity"]),
                    contrast(a["adaptive minus listen"]),
                    pct(a["relation_only"]["mean"]),
                ]
            )
            + "|"
        )
    lines += [
        "",
        "|模型|原事件 逐題 / 極性 / 重聽 %|新事件 逐題 / 極性 / 重聽 %|逐題實際重聽：原事件 / 新事件 %（三 seed）|",
        "|---|---:|---:|---:|",
    ]
    for name, r in res.items():
        a = r["accuracy"]
        vals = [
            " / ".join(pct(a[g][k]["mean"]) for k in ("adaptive", "polarity", "listen"))
            for g in ("old", "new")
        ]
        freq = r["route_by_role"]["adaptive"]
        lines.append(
            f"|{MODELS[name]}|{vals[0]}|{vals[1]}|{pct(freq['old'])} / {pct(freq['new'])}|"
        )
    lines += [
        "",
        "## 實測讀取成本",
        "",
        "模型已載入，封包在 RAM。計時從拆封前到兩個選項排列輸出完成，含同步、路由、必要的 Opus 解碼、音訊編碼和回答。每個方法在 seed 17 獨立實跑。單題不沿用之前的特徵；連問八題時，各方法有自己的特徵快取。每段輪替方法順序。語意配對事先快取另列，該欄不含首次建表成本。訓練、模型載入、封包寫入及磁碟 I/O 不含在讀取時間內。",
        "",
        "|模型與情境|逐題 / 極性 / 重聽，平均 ms/題|逐題 / 極性 / 重聽，中位 ms/題|逐題 / 極性，重聽比例 %|逐題減直接重聽 ms [95% CI]|極性路由已建表 ms/題|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in res.items():
        for mode in ("cold", "session"):
            t = r["timing"][mode]
            means = " / ".join(
                f"{t[k]['ms']['mean']:.1f}" for k in ("adaptive", "polarity", "listen")
            )
            p50 = " / ".join(
                f"{t[k]['p50']:.1f}" for k in ("adaptive", "polarity", "listen")
            )
            memo = (
                f"{t['memoized_polarity']['ms']['mean']:.1f}"
                if mode == "session"
                else "—"
            )
            lines.append(
                f"|{MODELS[name]} {'單題' if mode == 'cold' else '連問'}|{means}|{p50}|{pct(t['adaptive']['relisten'])} / {pct(t['polarity']['relisten'])}|{contrast(t['adaptive minus listen'], 1)}|{memo}|"
            )
    lines += [
        "",
        "## 判斷沿用的條件",
        "",
        "下表比較只用文字關係，以及加上各模型的沿用收益估計。重聽比例平均三個 seed。",
        "",
        "|模型|只用關係的重聽比例 %|完整路由的重聽比例 %|完整減只用關係，準確率百分點 [95% CI]|",
        "|---|---:|---:|---:|",
    ]
    for name, r in res.items():
        vals = [
            np.mean([v[k] for v in r["route_by_seed"].values()])
            for k in ("relation_only", "adaptive")
        ]
        lines.append(
            f"|{MODELS[name]}|{pct(vals[0])}|{pct(vals[1])}|{contrast(r['accuracy']['all']['adaptive minus relation_only'])}|"
        )
    lines += [
        "",
        "在文字關係允許沿用的樣本中，分別對照收益估計接受、否決的兩群。每格為該群占所有錄音／題目／seed 組合的比例，以及該群實際「讀表頭減重聽」的正確率差。這是條件描述，兩群的問題組成不同。",
        "",
        "|模型|接受：占比 / 實際差 (pp)|否決：占比 / 實際差 (pp)|",
        "|---|---:|---:|",
    ]
    for n, r in res.items():
        v = r["advantage_check"]
        vals = []
        for k in ("accepted", "vetoed"):
            diff = v[k]["header_minus_audio"]
            delta = f"{100 * diff:+.1f}" if diff is not None else "—"
            vals.append(f"{pct(v[k]['fraction_of_all'])}% / {delta}")
        lines.append("|" + "|".join([MODELS[n]] + vals) + "|")
    lines += [
        "",
        "## 在單筆封包上提問",
        "",
        "從專案根目錄執行下列命令。第一行將本輪第一筆 Voxtral 封包輸出到尚不存在的路徑。第二行使用該封包回答兩個新問題，若走音訊路徑，同次呼叫可沿用已解碼的特徵。封包本身只有 BF16 座標、原問題與 Opus，模型名稱和 writer seed 由呼叫端指定。",
        "",
        "```sh",
        f".venv/bin/python final_event_k4/adaptive_route/use_archive.py voxtral export 17 {read(OUT / 'manifest.json')[0]['id']} final_event_k4/tmp/adaptive-example.bin",
        "bash final_event_k4/repair/launch.sh 5 voxtral 17 adaptive_ask ask 17 final_event_k4/tmp/adaptive-example.bin 'Is the wind audible?' 'Do you hear a bird singing?'",
        "```",
        "",
        "未標記事件依 FSD50K 標籤視為缺席；自然英文對話、基礎模型預訓練重疊及其他硬體上的成本尚未驗證。",
    ]
    lines += [
        "",
        "在專案根目錄用 `python final_event_k4/adaptive_route/analyze.py --predictions-only` 可從已保存的預測和計時重算所有表格；預設模式另外逐位元組核對封包。",
        "",
        "[讀取成本與正確率圖（seed 17）](accuracy_cost.pdf) · [固定協定](protocol.txt) · [凍結權重](weights.json) · [路由程式](routing.py) · [完整結果、各 seed 與成對區間](summary.json) · [單卡重現](run.sh)",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    clips = read(OUT / "manifest.json")
    info = sources(clips)
    weights = read(OUT / "weights.json")
    assert all(digest(Path(k)) == v for k, v in weights["development_hashes"].items())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions-only",
        action="store_true",
        help="Recompute from hash-checked headers, predictions and timing without cached audio.",
    )
    args = parser.parse_args()
    results = {n: analyze(n, clips, weights, not args.predictions_only) for n in MODELS}
    (OUT / "summary.json").write_text(
        json.dumps(dict(cohort=info, models=results), indent=2, allow_nan=False) + "\n"
    )
    report(results, info)

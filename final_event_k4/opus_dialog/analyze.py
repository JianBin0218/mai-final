"""Audit standalone archives, identical evidence, route decisions and paired seven-turn costs."""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from questions import turns

ROOT = Path("final_event_k4")
OUT = ROOT / "opus_dialog"
BASE = ROOT / "opus_confirm"
CACHE = ROOT / "cache/opus_dialog"
OLD_CACHE = ROOT / "cache/opus_confirm"
MODELS = {"qwen": "Qwen2-Audio", "dasheng": "MiDashengLM", "voxtral": "Voxtral"}
SEEDS = [17, 23, 41]
PLANS = [
    "pure/audio",
    "axis/audio",
    "axis/exact",
    "direct/exact",
    "axis/semantic",
    "direct/semantic",
    "axis/oracle",
    "direct/oracle",
]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def interval(estimate, draws):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"value": float(estimate), "low": float(lo), "high": float(hi)}


def mean_ci(v):
    a = v.sort_index().to_numpy()
    ix = np.random.default_rng(20261220).integers(len(a), size=(10000, len(a)))
    return interval(a.mean(), a[ix].mean(1))


def med_ci(d):
    a = np.asarray(d).reshape(48, 4)
    ix = np.random.default_rng(20261220).integers(48, size=(10000, 48))
    return interval(
        np.median(a),
        np.concatenate([np.median(a[b], axis=(1, 2)) for b in np.array_split(ix, 20)]),
    )


def verify(name, clips, third):
    f = OUT / name
    w = json.loads((f / "write.json").read_text())
    read = json.loads((f / "read.json").read_text())
    for audit in (w, read):
        for k, path in [
            ("protocol", OUT / "protocol.txt"),
            ("questions", OUT / "questions.py"),
            ("manifest", BASE / "manifest.json"),
        ]:
            assert audit[k] == digest(path)
    assert read["third"] == digest(OUT / "third_event.json")
    assert read["write.json"] == digest(f / "write.json") and w["raw"] == digest(
        f / "write.csv"
    )
    assert w["parent"] == digest(BASE / name / "pack.json")
    for k in ["scores.csv", "read_costs.csv", "routes.json"]:
        assert read[k] == digest(f / k)
    prior = json.loads((BASE / name / "pack.json").read_text())
    writer = pd.read_csv(f / "write.csv", dtype={"id": str, "axis": str, "direct": str})
    assert not writer.duplicated(["id", "seed"]).any() and len(writer) == 576
    headers = {}
    for v in writer.itertuples():
        k = f"{v.id}-{v.seed}.bin"
        a = (OLD_CACHE / name / k).read_bytes()
        b = (CACHE / name / k).read_bytes()
        assert hashlib.sha256(a).hexdigest() == prior["records"][v.id][str(v.seed)]
        assert (
            hashlib.sha256(b).hexdigest() == w["records"][k]
            and a[2:] == b[2:]
            and len(a) <= 24576
        )
        assert a[:2].hex() == v.axis and b[:2].hex() == v.direct
        for arm, rec in [("axis", a), ("direct", b)]:
            headers[v.id, v.seed, arm] = int(
                struct.unpack("<f", b"\0\0" + rec[:2])[0] > 0
            )
    scores = pd.read_csv(f / "scores.csv", dtype={"id": str})
    cost = pd.read_csv(f / "read_costs.csv", dtype={"id": str})
    expected = []
    gold_routes = {}
    for c in clips:
        script = turns(c)
        if c["id"] in third:
            x = third[c["id"]]
            c = dict(c, third=x["third"])
            script.append(("third_event", x["query"], "audio", "third", 0))
        for j, (kind, q, branch, field, inv) in enumerate(script):
            assert gold_routes.setdefault((c["writer"], q), branch) == branch
            expected.append(
                dict(
                    id=c["id"],
                    group=c["group"],
                    turn=j,
                    kind=kind,
                    truth=c[field] ^ inv,
                    source=c["writer"],
                    query=q,
                    gold=branch,
                )
            )
    exp = pd.DataFrame(expected)
    routes = json.loads((f / "routes.json").read_text())
    table = {(r["source"], r["query"]): r for r in routes}
    assert set(table) == set(gold_routes) and all(
        table[k]["gold"] == v for k, v in gold_routes.items()
    )
    exp["semantic"] = [table[s, q]["branch"] for s, q in zip(exp.source, exp["query"])]
    exp["exact"] = np.where(exp.kind.eq("exact"), "same", "audio")
    scores["plan"] = scores.arm + "/" + scores.policy
    assert set(scores.plan) == set(PLANS) and set(scores.seed) == set(SEEDS)
    assert not scores.duplicated(["id", "seed", "turn", "plan"]).any()
    assert len(scores) == len(exp) * len(PLANS) * 3
    d = scores.merge(
        exp, on=["id", "group", "turn", "kind", "truth"], validate="many_to_one"
    )
    assert len(d) == len(scores) and d[["yes0", "yes1"]].isin([0, 1]).all().all()
    selected = np.select(
        [d.policy == "oracle", d.policy == "semantic", d.policy == "exact"],
        [d.gold, d.semantic, d.exact],
        default="audio",
    )
    assert (d.branch == selected).all()
    for v in d[d.branch != "audio"].itertuples():
        assert (
            v.yes0
            == v.yes1
            == (headers[v.id, v.seed, v.arm] ^ int(v.branch == "opposite"))
        )
    audio = d[(d.branch == "audio") & (d.arm != "pure")]
    assert audio.groupby(["id", "kind"])[["yes0", "yes1"]].nunique().eq(1).all().all()
    prior_scores = pd.read_csv(BASE / name / "scores.csv", dtype={"id": str})
    back = d[
        (d.plan.isin(["pure/audio", "axis/exact"])) & (d.kind.isin(["exact", "new"]))
    ].copy()
    back["question"] = back.kind.map({"exact": "original", "new": "followup"})
    back["arm"] = back.arm.replace("axis", "split")
    aligned = back.merge(
        prior_scores,
        on=["id", "group", "seed", "arm", "question", "truth"],
        suffixes=("", "_previous"),
        validate="one_to_one",
    )
    assert len(aligned) == len(prior_scores) == len(back)
    # Check native scores across independently executed batches, keeping any discrepancies visible.
    mismatches = int(
        (aligned.yes0 != aligned.yes0_previous).sum()
        + (aligned.yes1 != aligned.yes1_previous).sum()
    )
    cost["plan"] = cost.arm + "/" + cost.policy
    assert (
        len(cost) == len(exp) * 6 and not cost.duplicated(["id", "turn", "plan"]).any()
    )
    assert (
        np.isfinite(cost[["ms", "cold_router_ms"]]).all().all()
        and cost.ms.gt(0).all()
        and cost.cold_router_ms.ge(0).all()
    )
    assert len(cost.merge(exp, on=["id", "turn"], validate="many_to_one")) == len(cost)
    return d, cost, writer, routes, mismatches


def accuracy(d, f):
    d["acc"] = (d.yes0.eq(d.truth).astype(float) + d.yes1.eq(d.truth)) * 0.5
    g = d.groupby(["kind", "group", "plan"]).acc.mean().unstack()
    primary = d[d.turn < 7]
    overall = primary.groupby(["group", "plan"]).acc.mean().unstack()
    seq = (
        primary.assign(
            c0=primary.yes0.eq(primary.truth), c1=primary.yes1.eq(primary.truth)
        )
        .groupby(["group", "id", "seed", "plan"])[["c0", "c1"]]
        .all()
        .mean(axis=1)
        .groupby(["group", "plan"])
        .mean()
        .unstack()
    )
    blocks = {k: v.droplevel("kind") for k, v in g.groupby("kind")}
    ref = d[d.kind == "reference"]
    for branch, key in [("opposite", "reference_old"), ("audio", "reference_new")]:
        blocks[key] = (
            ref[ref.gold == branch].groupby(["group", "plan"]).acc.mean().unstack()
        )
    blocks.update(seven=overall, all_seven=seq)
    results = {}
    for k, v in blocks.items():
        v = v.copy()
        for a, b in [
            ("axis/semantic", "direct/semantic"),
            ("axis/exact", "direct/exact"),
            ("axis/semantic", "axis/exact"),
            ("axis/semantic", "pure/audio"),
            ("axis/oracle", "axis/semantic"),
        ]:
            v[a + " minus " + b] = v[a] - v[b]
        results[k] = {col: mean_ci(val) for col, val in v.items()}
    per_seed = d.groupby(["seed", "kind", "plan"]).acc.mean().unstack()
    per_seed.to_csv(f / "by_seed.csv")
    return results


def costs(cost, w, codec, clips):
    ids = [c["id"] for c in sorted(clips, key=lambda c: (c["group"], c["id"]))]
    v = w.query("seed==17").set_index("id").loc[ids]
    split = codec.loc[ids, "split_ms"]
    pure = codec.loc[ids, "pure_ms"]
    write = {
        "pure": pure,
        "direct": split + v.writer_ms + v.direct_ms,
        "axis": split + v.writer_ms + v.axis_ms,
    }
    raw = (
        cost[cost.turn < 7]
        .groupby(["id", "plan"])[["ms", "cold_router_ms"]]
        .sum()
        .unstack()
        .loc[ids]
    )
    parts = {
        "codec_pure": pure,
        "codec_split": split,
        "writer": v.writer_ms,
        "axis_header": v.axis_ms,
        "direct_header": v.direct_ms,
    }
    for arm, series in write.items():
        parts[arm + " write"] = series
    for plan in raw["ms"]:
        arm = plan.split("/")[0]
        lookup = raw["ms"][plan]
        cold = lookup + raw["cold_router_ms"][plan]
        parts[plan + " read"] = lookup
        parts[plan + " cold_read"] = cold
        parts[plan + " total"] = write[arm] + lookup
        parts[plan + " cold_total"] = write[arm] + cold
    for policy in ("exact", "semantic"):
        for suffix in (" read", " total", " cold_total"):
            for other in ("direct/" + policy, "pure/audio"):
                k = "axis/" + policy + suffix
                parts[k + " minus " + other] = parts[k] - parts[other + suffix]
    for arm in ("axis", "direct"):
        parts[arm + " write minus pure"] = write[arm] - write["pure"]
    parts["axis write minus direct"] = write["axis"] - write["direct"]
    return {key: med_ci(s.to_numpy()) for key, s in parts.items()}


def analyze(name, clips, third, codec):
    f = OUT / name
    d, c, w, routes, disagree = verify(name, clips, third)
    cm = pd.crosstab(
        pd.Series([r["gold"] for r in routes], name="gold"),
        pd.Series([r["branch"] for r in routes], name="chosen"),
    )
    cm.to_csv(f / "route_confusion.csv")
    choices = d[
        (d.kind == "exact") & d.plan.isin(["axis/exact", "direct/exact"])
    ].pivot(index=["group", "id", "seed", "truth"], columns="plan", values="yes0")
    right = choices.eq(choices.index.get_level_values("truth"), axis=0)
    fixed = (right["axis/exact"] & ~right["direct/exact"]).groupby(level="group").mean()
    lost = (~right["axis/exact"] & right["direct/exact"]).groupby(level="group").mean()
    return dict(
        accuracy=accuracy(d, f),
        milliseconds=costs(c, w, codec, clips),
        repaired_fraction=mean_ci(fixed),
        introduced_error_fraction=mean_ci(lost),
        route_confusion=cm.to_dict(orient="index"),
        route_pairs=len(routes),
        route_correct=sum(r["gold"] == r["branch"] for r in routes),
        prior_choice_mismatches=disagree,
        route_cold_once_ms=sum(r["ms"] for r in routes if r["source"] != r["query"]),
    )


def report(out):
    def pct(a):
        return f"{100 * a['value']:.1f}"

    def delta(a):
        return (
            f"{100 * a['value']:+.1f} [{100 * a['low']:+.1f}, {100 * a['high']:+.1f}]"
        )

    lines = [
        "# 相同 writer 與 Opus 的答案快取比較",
        "",
        "沿用先前評過的 192 段 FSD50K 錄音。48 個來源組，writer seed 17、23、41，兩種答案排列。每筆上限 24 KiB。座標與直接答案使用完全相同的四向量 latent、原題文字與 Opus 位元串。直接快取使用原生 reader 在兩種選項排列上的平均 Yes 分數差；兩種封包都把有號值存成兩位元組 BF16，再讀正負號。純 Opus 使用它原有的完整位元組配額。",
        "",
        "## 原題上的獨立貢獻",
        "",
        "| 模型 | 純 Opus | 直接存答案 | 存座標 | 座標減直接答案，百分點 [95% 區間] |",
        "|---|---:|---:|---:|---:|",
    ]
    for n, r in out.items():
        a = r["accuracy"]["exact"]
        lines.append(
            f"| {MODELS[n]} | {pct(a['pure/audio'])}% | {pct(a['direct/exact'])}% | {pct(a['axis/exact'])}% | {delta(a['axis/exact minus direct/exact'])} |"
        )
    lines += [
        "",
        "## 連續問答",
        "",
        "每段依序回答七題。四組真值組合均衡，每個來源組固定題序；兩種題序交替。指涉題提供前一句實際使用者問題，評估在受控上下文中的理解。上一輪模型答案不回填。精確比對只在原句重現時讀表頭。語意路由僅依兩句文字判斷應沿用答案、反轉答案或回到聲音，無法確定時走聲音。理想路由使用已知語意關係作為診斷對照。",
        "",
        "| 模型 | 純 Opus | 直接＋精確 | 座標＋精確 | 直接＋語意 | 座標＋語意 | 座標＋理想路由 | 七題全對：純／座標語意 | 文字路由判對 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n, r in out.items():
        a = r["accuracy"]["seven"]
        s = r["accuracy"]["all_seven"]
        vals = [
            pct(a[k])
            for k in (
                "pure/audio",
                "direct/exact",
                "axis/exact",
                "direct/semantic",
                "axis/semantic",
                "axis/oracle",
            )
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    MODELS[n],
                    *vals,
                    pct(s["pure/audio"]) + " / " + pct(s["axis/semantic"]),
                    f"{r['route_correct']}/{r['route_pairs']}",
                ]
            )
            + " |"
        )
    lines += [
        "",
        "各欄為正確率（%）。下表每格依序為純 Opus／直接答案＋語意／座標＋語意。獨立第八題只在有第三種事件正反配對的 23 組、46 段錄音上計分，與七題主分析分開。",
        "",
        "| 問題 | Qwen2-Audio | MiDashengLM | Voxtral |",
        "|---|---:|---:|---:|",
    ]
    for k, label in [
        ("old_para", "原事件改寫"),
        ("old_absent", "原事件否定"),
        ("new", "新事件"),
        ("new_para", "新事件改寫"),
        ("new_absent", "新事件否定"),
        ("reference", "承接上一問的否定"),
        ("reference_old", "其中指向原事件"),
        ("reference_new", "其中指向新事件"),
        ("third_event", "第三種事件"),
    ]:
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(
                " / ".join(
                    pct(r["accuracy"][k][j])
                    for j in ("pure/audio", "direct/semantic", "axis/semantic")
                )
                for r in out.values()
            )
            + " |"
        )
    lines += [
        "",
        "## 寫入與讀取成本",
        "",
        "以下為成對錄音上的單筆時間中位數（毫秒），依序為純 Opus／直接答案／座標。包含原波形轉換、專案原有的 Opus 搜尋配置、writer、各自的表頭與實際七輪讀取。各時間為分段實測後逐錄音相加，再取中位數。共同步驟在每一臂各計一次。寫入與讀取分別由獨立程序執行。這個成本模型從錄音開始建檔；若應用程式在建檔前就已算出原題答案，直接快取可沿用該次推論。三模型依序共用單卡；耗時包含本專案多次試編以貼合位元組上限的成本，各數值適用於本機實作。時鐘排除模型載入、磁碟封包存取及訓練。七輪內可重用聲學特徵，語意路由分為已快取文字關係與每段首次分類的成本估計。",
        "",
        "| 模型 | 寫入 | 精確比對寫＋讀 | 語意寫＋讀（文字關係已快取） | 語意寫＋讀（文字關係皆須計算） |",
        "|---|---:|---:|---:|---:|",
    ]
    for n, r in out.items():
        m = r["milliseconds"]

        def times(keys):
            return " / ".join(f"{m[k]['value']:.1f}" for k in keys)

        lines.append(
            "| "
            + " | ".join(
                [
                    MODELS[n],
                    times(["pure write", "direct write", "axis write"]),
                    times(
                        ["pure/audio total", "direct/exact total", "axis/exact total"]
                    ),
                    times(
                        [
                            "pure/audio total",
                            "direct/semantic total",
                            "axis/semantic total",
                        ]
                    ),
                    times(
                        [
                            "pure/audio cold_total",
                            "direct/semantic cold_total",
                            "axis/semantic cold_total",
                        ]
                    ),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "若不同錄音共用已判斷過的文字關係，建表成本可以攤提。這裡列出全部七題與補充第八題的不同文字配對首次實測總時間，包含每個 checkpoint 自己的文字推論。",
    ]
    for name, r in out.items():
        lines.append(
            f"- {MODELS[name]} 共 {r['route_pairs']} 組文字配對，首次分類合計 {r['route_cold_once_ms'] / 1000:.2f} 秒。"
        )
    lines += [
        "",
        "| 模型 | 座標寫入減直接快取 (ms) | 座標＋精確端到端減純 Opus (ms) | 座標＋語意端到端減純 Opus，文字已快取 (ms) | 七題座標語意減座標精確 (百分點) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in out.items():
        m = r["milliseconds"]

        def paired(k):
            a = m[k]
            return f"{a['value']:+.1f} [{a['low']:+.1f}, {a['high']:+.1f}]"

        lines.append(
            "| "
            + " | ".join(
                [
                    MODELS[name],
                    paired("axis write minus direct"),
                    paired("axis/exact total minus pure/audio"),
                    paired("axis/semantic total minus pure/audio"),
                    delta(r["accuracy"]["seven"]["axis/semantic minus axis/exact"]),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "更多資料包括每個題型與成對差的來源組 bootstrap 區間、逐 seed 得分、每一步寫入與讀取的時間、每個文字關係的初次分類時間。精確題與新事件的原有基準逐選項重驗差異數（分母每模型 4608）為 "
        + ", ".join(
            f"{MODELS[n]} {v['prior_choice_mismatches']}" for n, v in out.items()
        )
        + "。",
        "",
        "CPU 彙整會讀取本目錄的逐題預測、分段計時、上一輪的原始預測，以及兩輪實驗的封包快取，逐位元組核對共同的 Opus。從頭重跑 GPU 評估另需還原上一輪 24 KiB 比較的錄音、模型與 writer 權重。",
        "",
        "[完整結果](summary.json) · [原始規格](protocol.txt) · [補充規格](third_protocol.txt) · [共卡負載](gpu_load.csv) · [第三事件配對](third_event.json) · [單卡重現](run.sh)",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


def main():
    clips = json.loads((BASE / "manifest.json").read_text())
    third = json.loads((OUT / "third_event.json").read_text())
    codec = pd.read_csv(OUT / "codec.csv", dtype={"id": str}).set_index(
        "id", verify_integrity=True
    )
    assert (
        set(codec.index) == {c["id"] for c in clips}
        and np.isfinite(codec.to_numpy()).all()
    )
    assert len(third) == 46 and len({v["group"] for v in third.values()}) == 23
    results = {n: analyze(n, clips, third, codec) for n in MODELS}
    (OUT / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    report(results)


if __name__ == "__main__":
    main()

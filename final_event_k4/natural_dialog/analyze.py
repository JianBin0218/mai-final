"""Verify paired dialogue trajectories and decompose the contribution of coordinate magnitude."""

import argparse
import struct
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from common import (
    OUT,
    PREV,
    ROOT,
    SEEDS,
    LIVE,
    ARMS,
    MODELS,
    read,
    save,
    sha,
    transcript,
    bind,
)

sys.path.insert(0, str(PREV.resolve()))
from routing import Router, text_features, confidence_features

NAMES = {"voxtral": "Voxtral", "qwen": "Qwen2-Audio", "dasheng": "MiDashengLM"}
TEXT_ARMS = ("full_transcript", "relation_transcript")


def ci(v):
    a = np.asarray(v, dtype=float)
    assert len(a) > 0 and np.isfinite(a).all()
    ix = np.random.default_rng(20261224).integers(len(a), size=(10000, len(a)))
    lo, hi = np.quantile(a[ix].mean(1), [0.025, 0.975])
    return dict(mean=float(a.mean()), low=float(lo), high=float(hi))


def aggregate(df, value):
    return (
        df.groupby(["group", "id", "seed", "arm"])[value]
        .mean()
        .groupby(["group", "arm"])
        .mean()
        .unstack()
    )


def source_check(clips):
    assert bind() == clips and len({c["uploader"] for c in clips}) == len(
        {c["sha256"] for c in clips}
    ) == len(clips)
    for key in ("id", "uploader", "sha256"):
        earlier = set()
        for study in (
            "confirm",
            "read_length",
            "split_store",
            "opus_confirm",
            "route_replication",
            "adaptive_route",
        ):
            p = read(ROOT / study / "manifest.json")
            earlier.update(
                c[key] for c in (p if isinstance(p, list) else p["dev"] + p["test"])
            )
        assert earlier.isdisjoint(c[key] for c in clips)
    groups = sorted(set(c["group"] for c in clips))
    for g in groups:
        rows = [c for c in clips if c["group"] == g]
        assert len(rows) == 4 and {(c["old"], c["new"]) for c in rows} == {
            (0, 1),
            (1, 0),
            (1, 1),
            (0, 0),
        }
    return dict(
        sessions=len(clips),
        groups=len(groups),
        turns=sum(len(c["turns"]) for c in clips),
        utterances=len(
            {t[k] for c in clips for t in c["turns"] for k in ("yes", "no")}
        ),
        conditional=sum(t["yes"] != t["no"] for c in clips for t in c["turns"]),
        referential=sum(t["context"] for c in clips for t in c["turns"]),
        events=len({c[k] for c in clips for k in ("wlabel", "tlabel")}),
    )


def verify(name, clips, verify_packets):
    f = OUT / name
    audit = read(f / "audit.json")
    assert all(sha(Path(k)) == v for k, v in audit["hashes"].items())
    weights = read(PREV / "weights.json")
    router = Router(weights, name)
    load_csv = lambda filename: pd.read_csv(
        f / filename, dtype={"id": str, "header": str, "donor": str}
    )
    heads = load_csv("headers.csv").set_index(["id", "seed"], verify_integrity=True)
    margins = {
        k: struct.unpack("<f", b"\0\0" + bytes.fromhex(r.header))[0]
        for k, r in heads.iterrows()
    }
    d, m, t = [load_csv(fn) for fn in ("scores.csv", "matched.csv", "timing.csv")]
    total = sum(len(c["turns"]) for c in clips)
    assert [len(d), len(m), len(t)] == [
        total * 3 * len(ARMS),
        total * 3 * (len(ARMS) + 2),
        total * 4,
    ]
    data = [
        df.set_index(["id", "seed", "turn", "arm"], verify_integrity=True).to_dict(
            "index"
        )
        for df in (d, m)
    ]
    clock = t.set_index(["id", "turn", "arm"], verify_integrity=True).to_dict("index")
    assert np.isfinite(t.ms).all() and (t.ms > 0).all()
    sem = {}
    streams = read(OUT / "streams.json")
    params = {}
    for c in clips:
        cid = c["id"]
        source = c["writer"]
        blob = None
        if verify_packets:
            bp = ROOT / "cache/opus_confirm/streams" / (cid + "-split.ogg")
            assert sha(bp) == streams[cid]["split"]["sha256"]
            blob = bp.read_bytes()
        acoustic = {}
        for s in SEEDS:
            v = margins[cid, s]
            hdr = heads.loc[cid, s]
            assert (
                2 + len(source.encode()) + 1 + streams[cid]["split"]["bytes"] <= 24576
            )
            if blob is not None:
                import hashlib

                assert (
                    hashlib.sha256(
                        bytes.fromhex(hdr.header) + source.encode() + b"\0" + blob
                    ).hexdigest()
                    == hdr.packet
                )
            donor = margins[hdr.donor, s]
            assert cid != hdr.donor and (v > 0) == (donor > 0)
            scale = router.fit["scale"][str(s)]
            replacements = {
                "full": v,
                "relation": v,
                "median": scale if v > 0 else -scale,
                "permuted": abs(donor) if v > 0 else -abs(donor),
            }
            for common, records in enumerate(data):
                for arm in (*ARMS, *TEXT_ARMS) if common else ARMS:
                    hist = [(source, int(v > 0))]
                    loaded = False
                    for j, turn in enumerate(c["turns"]):
                        r = records[cid, s, j, arm]
                        prev = hist[-1][1]
                        q = turn["yes"] if prev else turn["no"]
                        prompt = transcript(hist, q)
                        assert (
                            r["query"],
                            r["prior_answer"],
                            r["context"],
                            r["role"],
                            r["truth"],
                            r["group"],
                        ) == (
                            q,
                            prev,
                            int(turn["context"]),
                            turn["role"],
                            c[turn["role"]] ^ turn["invert"],
                            c["group"],
                        )
                        b = r["branch"]
                        answer = r["answer"]
                        if arm == "listen":
                            assert b == "audio"
                        elif arm == "polarity":
                            assert sem.setdefault((source, q), b) == b
                        else:
                            a = arm.removesuffix("_transcript")
                            decision = router.decide(
                                source, prompt if a != arm else q, replacements[a], s
                            )
                            assert b == decision[int(a == "relation")]
                        if b == "audio":
                            assert acoustic.setdefault(prompt, answer) == answer
                        else:
                            assert answer == int((v > 0) ^ (b == "opposite"))
                        if common:
                            direct = data[0][cid, s, j, "listen"]["answer"]
                            hist.append((q, direct))
                            if arm == "full":
                                params[cid, s, j] = (q, direct, r["truth"], answer)
                        else:
                            hist.append((q, answer))
                            if s == 17 and arm in LIVE:
                                row = clock[cid, j, arm]
                                assert (
                                    row["answer"],
                                    row["branch"],
                                    row["encoded"],
                                ) == (answer, b, int(b == "audio" and not loaded))
                                loaded |= b == "audio"
        for s in SEEDS:
            assert sorted(heads.xs(s, level="seed").donor) == sorted(
                heads.xs(s, level="seed").index
            )
    for df in (d, m):
        df["acc"] = df.answer == df.truth
        df["audio"] = df.branch == "audio"
    return d, m, t, params, margins, router, audit


def shuffle_test(clips, params, margins, router):
    n = len(clips)
    k = max(len(c["turns"]) for c in clips)
    shape = (n, 3, k)
    offset = np.zeros(shape)
    slope = np.zeros(shape)
    eligible = np.zeros(shape, bool)
    ok_audio = np.zeros(shape)
    advantage = np.zeros(shape)
    observed = np.zeros(shape)
    strength = np.zeros((n, 3))
    strata = {}
    for i, c in enumerate(clips):
        cid = c["id"]
        src = c["writer"]
        length = len(c["turns"])
        strata.setdefault(tuple(margins[cid, s] > 0 for s in SEEDS), []).append(i)
        for z, s in enumerate(SEEDS):
            v = margins[cid, s]
            scale = router.fit["scale"][str(s)]
            strength[i, z] = np.log1p(min(abs(v) / scale, 20))
            for j in range(length):
                q, answer, truth, full = params[cid, s, j]
                l = router.matrix @ text_features(src, q) + router.bias
                exp = np.exp(l - l.max())
                prob = exp / exp.sum()
                a = prob.argmax()
                rev = a == 1
                eligible[i, z, j] = a != 0 and prob[a] >= 0.55
                feat = np.array(confidence_features(prob, v, scale, rev))
                feat[4:8] = 0
                offset[i, z, j] = router.coef @ feat + router.fit["bias"]
                slope[i, z, j] = router.coef[4:8] @ [
                    1,
                    max(prob[1:]),
                    int((v > 0) ^ rev),
                    int(rev),
                ]
                ok_audio[i, z, j] = (answer == truth) / length
                advantage[i, z, j] = (
                    int(int((v > 0) ^ rev) == truth) - int(answer == truth)
                ) / length
                observed[i, z, j] = (full == truth) / length

    def accuracy(mag):
        use = eligible & ((offset + slope * mag[:, :, None]) >= 0)
        return float((ok_audio + use * advantage).sum(-1).mean())

    obs = accuracy(strength)
    assert np.isclose(obs, observed.sum(-1).mean())
    rng = np.random.default_rng(202612241)
    draws = []
    for _ in range(1000):
        idx = np.arange(n)
        for members in strata.values():
            idx[members] = rng.permutation(members)
        draws.append(accuracy(strength[idx]))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(
        observed=obs,
        permuted_mean=float(np.mean(draws)),
        null_low=float(lo),
        null_high=float(hi),
        upper_tail=float((1 + np.count_nonzero(np.array(draws) >= obs - 1e-13)) / 1001),
        stratum_sizes=list(map(len, strata.values())),
    )


def opening_discrimination(clips, margins):
    # Pair correct vs incorrect openings within each seed and stored sign. Ties get half credit.
    groups = np.array([c["group"] for c in clips])
    count = len(set(groups))
    numerator = np.zeros((count, count))
    denominator = np.zeros_like(numerator)
    acc = []
    truth = np.array([c["old"] for c in clips])
    for seed in SEEDS:
        v = np.array([margins[c["id"], seed] for c in clips])
        sign = v > 0
        correct = sign == truth
        acc.append(float(correct.mean()))
        ix, jx = np.nonzero(
            correct[:, None] & ~correct[None, :] & (sign[:, None] == sign[None, :])
        )
        diff = np.abs(v[ix]) - np.abs(v[jx])
        np.add.at(
            numerator,
            (groups[ix], groups[jx]),
            (diff > 0).astype(float) + 0.5 * (diff == 0),
        )
        np.add.at(denominator, (groups[ix], groups[jx]), 1.0)
    counts = np.random.default_rng(20261224).multinomial(
        count, [1 / count] * count, size=10000
    )

    def total(x):
        return ((counts @ x) * counts).sum(1)

    den = total(denominator)
    draws = total(numerator)[den > 0] / den[den > 0]
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(
        opening_accuracy=float(np.mean(acc)),
        within_sign_auc=float(numerator.sum() / denominator.sum()),
        low=float(low),
        high=float(high),
        pairs=int(denominator.sum()),
    )


def stats(name, clips, verify_packets=True):
    d, m, t, params, margins, router, audit = verify(name, clips, verify_packets)
    result = dict(gpus=audit["gpu"])
    for label, df in [("own", d), ("matched", m)]:
        v = aggregate(df, "acc")
        freq = aggregate(df, "audio")
        st = dict(
            accuracy={k: ci(v[k]) for k in v},
            relisten={k: float(freq[k].mean()) for k in v},
            delta={"full minus " + k: ci(v.full - v[k]) for k in v if k != "full"},
        )
        st["by_seed"] = {
            int(seed): {
                k: float(val) for k, val in aggregate(rows, "acc").mean().items()
            }
            for seed, rows in df.groupby("seed")
        }
        result[label] = st
    pivot = m.pivot(
        index=["group", "id", "seed", "turn"], columns="arm", values="branch"
    )
    props = {(c["id"], j): t for c in clips for j, t in enumerate(c["turns"])}
    matched = m.copy()
    matched["correct_reuse"] = [
        r.branch == ("opposite" if props[r.id, r.turn]["invert"] else "same")
        for r in matched.itertuples()
    ]
    result["matched_route_quality"] = {}
    for ctx, rows in [("all", matched), ("referential", matched[matched.context == 1])]:
        old = rows[rows.role == "old"]
        new = rows[rows.role == "new"]
        result["matched_route_quality"][ctx] = dict(
            correct_reuse_old=aggregate(old, "correct_reuse").mean().to_dict(),
            false_reuse_independent=(1 - aggregate(new, "audio").mean()).to_dict(),
        )
    result["magnitude_flips"] = {
        k: float((pivot.full != pivot[k]).mean())
        for k in ("median", "permuted", "relation")
    }
    result["opening_discrimination"] = opening_discrimination(clips, margins)
    result["shuffle"] = shuffle_test(clips, params, margins, router)
    d.groupby(["arm", "role", "context"])[["acc", "audio"]].mean().to_csv(
        OUT / name / "by_turn_type.csv"
    )
    r = {}
    t = t.merge(
        pd.DataFrame([dict(id=c["id"], group=c["group"]) for c in clips]),
        on="id",
        validate="many_to_one",
    )
    t["audio"] = t.branch == "audio"
    sessions = t.groupby(["group", "id", "arm"]).agg(
        ms=("ms", "mean"),
        session_ms=("ms", "sum"),
        audio=("audio", "mean"),
        encodes=("encoded", "sum"),
    )
    timing = sessions.groupby(["group", "arm"]).mean()
    comp = timing.ms.unstack()
    for a in LIVE:
        vals = timing.xs(a, level="arm")
        z = t[t.arm == a]
        r[a] = dict(
            ms=ci(vals.ms),
            session_ms=float(vals.session_ms.mean()),
            p50=float(z.ms.median()),
            p95=float(z.ms.quantile(0.95)),
            audio=float(vals.audio.mean()),
            encodes_per_session=float(vals.encodes.mean()),
        )
    r["delta"] = {k: ci(comp.full - comp[k]) for k in LIVE if k != "full"}
    result["read_cost"] = r
    own = d.pivot(index=["id", "seed", "turn"], columns="arm", values="query")
    result["different_utterance_from_listen"] = {
        a: float((own[a] != own.listen).mean()) for a in ARMS
    }
    sequences = d.pivot(
        index=["id", "seed", "turn"], columns="arm", values="answer"
    ).sort_index()
    result["different_history_from_listen"] = {}
    for arm in ARMS:
        discrepancy = sequences[arm] != sequences.listen
        past = discrepancy.groupby(level=["id", "seed"]).cumsum() - discrepancy.astype(
            int
        )
        result["different_history_from_listen"][arm] = float(
            ((past > 0) | (own[arm] != own.listen)).mean()
        )
    primary = d[d.arm.isin(LIVE)]
    result["realized_question_count"] = int(primary["query"].nunique())
    variants = primary.groupby(["id", "turn"])["query"].nunique()
    result["conditional_positions_with_both_wordings"] = int((variants == 2).sum())
    result["by_context"] = {}
    for ctx, df in d.groupby("context"):
        a = aggregate(df, "acc")
        result["by_context"][int(ctx)] = {k: float(a[k].mean()) for k in a}
    return result


def fmt(val):
    return f"{100 * val:.1f}"


def delta(z, scale=100):
    return (
        f"{scale * z['mean']:+.1f} [{scale * z['low']:+.1f}, {scale * z['high']:+.1f}]"
    )


def report(r, info):
    lines = [
        "# 凍結路由的多輪對話測試",
        "",
        f"{info['sessions']} 段不同來源錄音，{info['groups']} 個四元組、{info['events']} 種事件。每段有一份單獨撰寫的英文對話。共 {info['turns']} 個計分回合、{info['utterances']} 個追問文字版本，其中 {info['conditional']} 個回合按上一答選措辭，{info['referential']} 個標為依賴上下文。開場問句也逐段撰寫。這是 Codex 撰寫的二元事件問答，並非收集真人對話。FSD 未標記事件按缺席處理。先鎖文字和路由、再執行三個模型。K=4、每個封包不超過 24 KiB；三個 writer seed 與兩種選項排列。使用兩排列平均有號分數發出單一 Yes/No。",
        "",
        "每個方法收到相同的起始問題與表頭答案。其後各自的回答會加入自己的對話歷史。凍結路由按原介面判斷當前問句；要求重聽時聲學 reader 看到完整已發生的對話。另有把完整歷史交給文字路由的診斷。每段先平均回合，再平均 seed，區間重抽完整錄音來源組。",
        "",
        "## 實際對話與讀取成本",
        "",
        "|模型|方法|正確率 %（三 seed）|重聽 %（三 seed）|平均 ms/題|中位 ms/題|平均 ms/對話|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "full": "完整",
        "relation": "文字關係",
        "polarity": "極性規則",
        "listen": "直接重聽",
    }
    for n, v in r.items():
        for a in LIVE:
            z = v["read_cost"][a]
            lines.append(
                f"|{NAMES[n]}|{names[a]}|{fmt(v['own']['accuracy'][a]['mean'])}|{fmt(v['own']['relisten'][a])}|{z['ms']['mean']:.1f}|{z['p50']:.1f}|{z['session_ms']:.1f}|"
            )
    lines += [
        "",
        "成本為 seed 17 的四組獨立實跑。各方法各自快取該段錄音的聲學特徵，每次重新判斷文字關係。含拆封、路由、必要的 Opus 解碼、聲學編碼、建立聲學提示和產生答覆。模型與封包已在記憶體；開場寫入、載入與磁碟 I/O 不計。其他 seed 只在未計時時重用完全相同的錄音／對話輸入的聲學答案。",
        "",
        "|模型|完整減文字關係，pp [95% CI]|完整減極性，pp [95% CI]|完整減重聽，pp [95% CI]|完整減文字關係，ms [95% CI]|",
        "|---|---:|---:|---:|---:|",
    ]
    for n, v in r.items():
        lines.append(
            "|"
            + "|".join(
                [NAMES[n]]
                + [
                    delta(v["own"]["delta"]["full minus " + a])
                    for a in ("relation", "polarity", "listen")
                ]
                + [delta(v["read_cost"]["delta"]["relation"], 1)]
            )
            + "|"
        )
    lines += [
        "",
        "## 座標強度",
        "",
        "固定原答案正負、模型、seed、文字、權重與門檻。median 將強度設為訓練分布中位數；permuted 將強度在相同模型、seed 與正負號的不同錄音之間交換。前兩欄是各走自己的對話，後兩欄固定相同的重聽對話歷史。差以百分點表示。",
        "",
        "|模型|完整減 median|完整減 permuted|同歷史完整減 median|同歷史完整減 permuted|同歷史強度改變路徑 %：median / permuted|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for n, v in r.items():
        vals = [
            delta(v[h]["delta"]["full minus " + a])
            for h in ("own", "matched")
            for a in ("median", "permuted")
        ]
        flips = v["magnitude_flips"]
        lines.append(
            "|"
            + "|".join(
                [NAMES[n]]
                + vals
                + [fmt(flips["median"]) + " / " + fmt(flips["permuted"])]
            )
            + "|"
        )
    lines += [
        "",
        "相同重聽歷史上，另將每段錄音的三個強度一起在三個正負號都相同的錄音間重排 1,000 次。下表範圍是置換分布，不是信賴區間。尾端比例是未校正的單側隨機化檢查。事前設定的實用等效範圍是 ±2 個百分點。",
        "",
        "|模型|原強度 %|置換平均 %|置換中央 95% 範圍 %|單側尾端比例|",
        "|---|---:|---:|---:|---:|",
    ]
    for n, v in r.items():
        z = v["shuffle"]
        lines.append(
            f"|{NAMES[n]}|{fmt(z['observed'])}|{fmt(z['permuted_mean'])}|{fmt(z['null_low'])} – {fmt(z['null_high'])}|{z['upper_tail']:.3f}|"
        )
    lines += [
        "",
        "## 相同提問歷史",
        "",
        "固定直接重聽分支的每一步實際對話，各方法回答相同的當前問題。最後一欄只改變傳給凍結完整路由的文字，將前文一起串入。",
        "",
        "|模型|完整 / 文字關係 / 極性 / 重聽 %|完整路由改讀整段歷史 %|",
        "|---|---:|---:|",
    ]
    for n, v in r.items():
        a = v["matched"]["accuracy"]
        lines.append(
            "|"
            + NAMES[n]
            + "|"
            + " / ".join(fmt(a[k]["mean"]) for k in LIVE)
            + "|"
            + fmt(a["full_transcript"]["mean"])
            + "|"
        )
    lines += [
        "",
        "[對話逐字稿](dialogues.txt) · [固定協定](protocol.txt) · [逐項統計](summary.json) · [鎖定的檔案雜湊](frozen.json) · [單卡重現](run.sh)",
    ]
    lines += [
        "",
        "主要對話中，標記為需前文辨認對象的回合另列如下。各列平均只涵蓋有這類回合的來源組和對話。最後一欄為完整與重聽分支歷史不同（含當前問句）的原始回合比例。",
        "",
        "|模型|依賴前文：完整 / 文字 / 極性 / 重聽 %|其餘回合：完整 / 文字 / 極性 / 重聽 %|見過不同歷史 %|",
        "|---|---:|---:|---:|",
    ]
    for n, v in r.items():
        a = v["by_context"]
        lines.append(
            "|"
            + NAMES[n]
            + "|"
            + "|".join(" / ".join(fmt(a[k][arm]) for arm in LIVE) for k in (1, 0))
            + "|"
            + fmt(v["different_history_from_listen"]["full"])
            + "|"
        )
    lines += [
        "",
        "主要四組與三個 seed 合計實際走到的追問文字版本數（最多 333）為 "
        + "、".join(f"{NAMES[n]} {v['realized_question_count']}" for n, v in r.items())
        + "。所有方法均使用同一份事先寫好的分支規則。",
        "",
        "[強度與第二階段的成對差異圖](magnitude.pdf) · [補充置換協定](supplement.txt)",
    ]
    lines += [
        "",
        "### 開場答案的強度（探索性）",
        "",
        "在同一 seed、相同答案正負號內，比較開場答對與答錯的錄音，估計答對時強度較高的機率（AUC，同分計半）。這測的是開場信心是否有辨識力；是否有助後續路由則由前述干預決定。",
        "",
        "|模型|開場座標答案正確率 %|同號 AUC [95% 來源組區間]|",
        "|---|---:|---:|",
    ]
    for n, v in r.items():
        z = v["opening_discrimination"]
        lines.append(
            f"|{NAMES[n]}|{fmt(z['opening_accuracy'])}|{z['within_sign_auc']:.3f} [{z['low']:.3f}, {z['high']:.3f}]|"
        )
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--predictions-only", action="store_true")
    args = p.parse_args()
    clips = read(OUT / "manifest.json")
    info = source_check(clips)
    r = {n: stats(n, clips, not args.predictions_only) for n in MODELS}
    save(OUT / "summary.json", dict(cohort=info, models=r))
    report(r, info)

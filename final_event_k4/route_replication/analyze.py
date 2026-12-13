"""Audit the source and prediction inventory, replay reader policies and compare matched quartets."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from policy import NEGATIVE, additional, guarded

ROOT = Path("final_event_k4")
OUT = ROOT / "route_replication"
sys.path.insert(0, str((ROOT / "opus_dialog").resolve()))
from questions import NOUN, turns

MODELS = {"voxtral": "Voxtral", "qwen": "Qwen2-Audio", "dasheng": "MiDashengLM"}
SEEDS = [17, 23, 41]
ARMS = [
    "pure",
    "axis/exact",
    "axis/semantic",
    "axis/guarded",
    "direct/exact",
    "direct/semantic",
    "direct/guarded",
]


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def by_group(df, col):
    return df.groupby("group")[col].mean()


def estimate(values):
    values = np.asarray(values, dtype=float)
    ix = np.random.default_rng(20261221).integers(
        len(values), size=(10000, len(values))
    )
    low, high = np.quantile(values[ix].mean(1), [0.025, 0.975])
    return [float(t) for t in (values.mean(), low, high)]


def audit_sources(clips):
    select = load(OUT / "selection.json")
    assert select["protocol"] == digest(OUT / "protocol.txt") and select[
        "manifest"
    ] == digest(OUT / "manifest.json")
    prior = load(ROOT / "opus_confirm/manifest.json")
    for folder in ["confirm", "read_length", "split_store"]:
        cohort = load(ROOT / folder / "manifest.json")
        prior += cohort["dev"] + cohort["test"]
    for field in ("id", "uploader", "sha256"):
        current = {c[field] for c in clips}
        assert len(current) == len(clips) and current.isdisjoint(
            c[field] for c in prior
        )
    assert all(
        {(c["old"], c["new"]) for c in clips if c["group"] == g}
        == {(0, 0), (0, 1), (1, 0), (1, 1)}
        for g in {c["group"] for c in clips}
    )


def layout_agreement(query, source, logits):
    if query == source:
        return "same"
    a, b, c, d = logits
    positive = [a[0] - a[1], b[1] - b[0]]
    negative = [c[0] - c[1], d[1] - d[0]]
    if min(positive) > 0 and max(negative) < 0:
        return "same"
    if min(negative) > 0 and max(positive) < 0:
        return "opposite"
    return "audio"


def polarity_branch(query, semantic):
    allowed = (semantic == "opposite") == bool(NEGATIVE.search(query))
    return semantic if allowed else "audio"


def previous_polarity(name):
    prior = ROOT / "opus_dialog" / name
    audit = load(prior / "read.json")
    for fname in ["routes.json", "scores.csv"]:
        assert digest(prior / fname) == audit[fname]
    routes = {
        (r["source"], r["query"]): r["branch"] for r in load(prior / "routes.json")
    }
    clips = load(ROOT / "opus_confirm/manifest.json")
    scores = pd.read_csv(prior / "scores.csv", dtype={"id": str})
    scores = scores[(scores.arm == "axis") & (scores.kind != "third_event")]
    scores = scores.set_index(["id", "seed", "kind", "policy"], verify_integrity=True)
    rows = []
    for c in clips:
        for seed in SEEDS:
            yes = int(scores.at[(c["id"], seed, "exact", "exact"), "yes0"])
            for kind, q, _, _, _ in turns(c):
                row = scores.loc[(c["id"], seed, kind, "audio")]
                semantic = scores.loc[(c["id"], seed, kind, "semantic")]
                assert semantic.branch == routes[c["writer"], q]
                route = polarity_branch(q, semantic.branch)
                truth = row.truth
                acc = (int(row.yes0 == truth) + int(row.yes1 == truth)) / 2
                if route != "audio":
                    acc = int((yes ^ int(route == "opposite")) == truth)
                before = (int(semantic.yes0 == truth) + int(semantic.yes1 == truth)) / 2
                rows.append((c["group"], acc, before, acc - before))
    means = (
        pd.DataFrame(rows, columns=["group", "polarity", "semantic", "delta"])
        .groupby("group")
        .mean()
    )
    return {key: estimate(means[key]) for key in means}


def analyze(name, clips):
    f = OUT / name
    audit = load(f / "audit.json")
    assert all(digest(Path(p)) == h for p, h in audit["hashes"].items())
    h = pd.read_csv(f / "headers.csv", dtype={"id": str, "header": str}).set_index(
        ["id", "seed", "arm"], verify_integrity=True
    )
    acoustic = pd.read_csv(f / "acoustic.csv", dtype={"id": str}).set_index(
        ["id", "kind"], verify_integrity=True
    )
    routes = {(r["source"], r["query"]): r for r in load(f / "routes.json")}
    rows, text = [], {}
    assert len(h) == len(clips) * 6 and len(acoustic) == len(clips) * 11
    for c in clips:
        cid, source = c["id"], c["writer"]
        blob = (ROOT / "cache/opus_confirm/streams" / (cid + "-split.ogg")).read_bytes()
        for seed in SEEDS:
            for arm in ("direct", "axis"):
                val = h.loc[(cid, seed, arm)]
                raw = bytes.fromhex(val.header)
                packet = raw + source.encode() + b"\0" + blob
                assert (
                    len(raw) == 2
                    and len(packet) <= 24576
                    and hashlib.sha256(packet).hexdigest() == val.packet_sha256
                )
                margin = np.frombuffer(b"\0\0" + raw, dtype="<f4")[0]
                assert np.isfinite(margin) and int(margin > 0) == val.yes
        for idx, (kind, q, gold, field, invert) in enumerate(
            turns(c) + additional(c, NOUN)
        ):
            a = acoustic.loc[(cid, kind)]
            assert (a["source"], a["query"], a.gold, a.truth, a.group) == (
                source,
                q,
                gold,
                c[field] ^ invert,
                c["group"],
            )
            r = routes[source, q]
            assert r["guarded"] == guarded(source, q, r["logits"])
            assert r["guarded"] == "audio" or r["guarded"] == r["semantic"]
            section = "seven" if idx < 7 else "novel"
            key = (source, q, section)
            assert text.setdefault(key, gold) == gold
            for seed in SEEDS:
                entry = dict(
                    id=cid,
                    group=c["group"],
                    seed=seed,
                    kind=kind,
                    section=section,
                    gold=gold,
                )
                for plan in ARMS:
                    arm, _, policy = plan.partition("/")
                    if arm == "pure":
                        acc = (int(a.pure0 == a.truth) + int(a.pure1 == a.truth)) / 2
                    else:
                        branch = (
                            ("same" if q == source else "audio")
                            if policy == "exact"
                            else r[policy]
                        )
                        if branch == "audio":
                            acc = (
                                int(a.split0 == a.truth) + int(a.split1 == a.truth)
                            ) / 2
                        else:
                            acc = int(
                                int(h.at[(cid, seed, arm), "yes"])
                                ^ int(branch == "opposite")
                                == a.truth
                            )
                    entry[plan] = float(acc)
                # Exploratory ablations use the same cached logits, headers and acoustic answers.
                semantic = r["semantic"]
                for tag, branch in (
                    ("polarity_only", polarity_branch(q, semantic)),
                    ("agreement_only", layout_agreement(q, source, r["logits"])),
                ):
                    if branch == "audio":
                        value = (
                            int(a.split0 == a.truth) + int(a.split1 == a.truth)
                        ) / 2
                    else:
                        value = int(
                            (
                                int(h.at[(cid, seed, "axis"), "yes"])
                                ^ int(branch == "opposite")
                            )
                            == a.truth
                        )
                    entry[tag] = value
                rows.append(entry)
    assert {(s, q) for s, q, _ in text} == set(routes)
    df = pd.DataFrame(rows)
    df.groupby(["seed", "kind"])[ARMS].mean().to_csv(f / "by_seed.csv")
    sections = {
        "exact": df[df.kind == "exact"],
        "seven": df[df.section == "seven"],
        "novel": df[df.section == "novel"],
    }
    results = {}
    for key, part in sections.items():
        grouped = part.groupby("group")[ARMS].mean()
        results[key] = {arm: estimate(grouped[arm]) for arm in ARMS}
        for tag in ("polarity_only", "agreement_only"):
            results[key][tag] = estimate(by_group(part, tag))
        for left, right in [
            ("axis/exact", "direct/exact"),
            ("axis/guarded", "axis/semantic"),
            ("axis/guarded", "axis/exact"),
            ("axis/guarded", "pure"),
            ("axis/guarded", "direct/guarded"),
        ]:
            results[key][left + " minus " + right] = estimate(
                grouped[left] - grouped[right]
            )
    results["primary_by_seed"] = {}
    for seed in SEEDS:
        d = sections["exact"][sections["exact"].seed == seed]
        results["primary_by_seed"][seed] = estimate(
            by_group(d, "axis/exact") - by_group(d, "direct/exact")
        )
    # Exploratory sensitivity to the event mix in this smaller replication.
    original = sections["exact"].groupby("group")[ARMS].mean()
    per_group = original["axis/exact"] - original["direct/exact"]
    writer = pd.Series({c["group"]: c["wlabel"] for c in clips})
    target = pd.Series({c["group"]: c["tlabel"] for c in clips})
    results["original_sensitivity"] = {}
    for field, labels in (("writer", writer), ("followup", target)):
        result = {}
        for label in sorted(set(labels)):
            keep = labels != label
            result[label] = {
                "omitted_quartets": int((~keep).sum()),
                "remaining_quartets": int(keep.sum()),
                "axis_minus_direct_omitting_label": estimate(per_group[keep]),
            }
        results["original_sensitivity"][field] = result
    results["routing"] = {}
    for section in sections.keys() - {"exact"}:
        stats = {}
        for pol in ("semantic", "guarded"):
            pairs = [(s, q, g) for (s, q, sec), g in text.items() if sec == section]
            independent = [routes[s, q][pol] for s, q, g in pairs if g == "audio"]
            reusable = [
                (routes[s, q][pol], g) for s, q, g in pairs if g != "audio" and s != q
            ]
            part = acoustic.reset_index()
            part = part[part.kind.isin(sections[section].kind)]
            audio_fraction = sum(
                routes[row["source"], row["query"]][pol] == "audio"
                for row in part.to_dict("records")
            ) / len(part)
            stats[pol] = dict(
                false_reuse=sum(v != "audio" for v in independent),
                independent_pairs=len(independent),
                correct_nonexact_reuse=sum(v == g for v, g in reusable),
                reusable_pairs=len(reusable),
                audio_fraction=audio_fraction,
            )
        results["routing"][section] = stats
    results["prior_polarity_exploratory"] = previous_polarity(name)
    results["gpu"] = audit["physical_gpu"]
    return results


def pct(value):
    return f"{value * 100:.1f}"


def diff(v):
    return f"{v[0] * 100:+.1f} [{v[1] * 100:+.1f}, {v[2] * 100:+.1f}]"


def report(results, clips):
    n = len(clips)
    lines = [
        "# 新來源上的答案座標與保守語意路由",
        "",
        f"{n} 段 FSD50K 錄音、{n // 4} 個配對組、{n} 位上傳者。每位上傳者、檔案 ID 與檔案雜湊均與前四批 FSD 錄音分開。全部四種事件真值組合在組內各有一例。模型與 K=4 writer 固定，三個 seed 共享同一批音訊。每筆封包上限 24 KiB。以下為兩種選項順序及三個 seed 平均正確率。差異以百分點表示，95% 區間按來源組 bootstrap 10,000 次。",
        "",
        "## 重問原題",
        "",
        "|模型|純 Opus %|直接答案 %|座標 %|座標減直接答案 [95% 區間]|seed 17 / 23 / 41 配對差|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m, r in results.items():
        a = r["exact"]
        seeds = " / ".join(f"{v[0] * 100:+.1f}" for v in r["primary_by_seed"].values())
        lines.append(
            f"|{MODELS[m]}|{pct(a['pure'][0])}|{pct(a['direct/exact'][0])}|{pct(a['axis/exact'][0])}|{diff(a['axis/exact minus direct/exact'])}|{seeds}|"
        )
    for section, title in [("seven", "七輪原腳本"), ("novel", "四個新問句")]:
        lines += [
            "",
            "## " + title,
            "",
            "|模型|純 Opus %|座標精確 %|座標舊路由 %|座標保守 %|直接答案保守 %|座標保守減舊路由 [95% 區間]|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m, r in results.items():
            a = r[section]
            vals = [
                pct(a[k][0])
                for k in (
                    "pure",
                    "axis/exact",
                    "axis/semantic",
                    "axis/guarded",
                    "direct/guarded",
                )
            ]
            lines.append(
                "|"
                + "|".join(
                    [MODELS[m]] + vals + [diff(a["axis/guarded minus axis/semantic"])]
                )
                + "|"
            )
        lines += [
            "",
            "以不同文字配對計算誤用與正確重用，以所有錄音問題計算讀聲音比例。後者影響計算量，本輪未計時。各欄依序為舊路由與保守路由。",
            "",
            "|模型|獨立事件誤用舊答案|相關非原句正確重用|讀聲音比例 %|",
            "|---|---:|---:|---:|",
        ]
        for m, r in results.items():
            s, g = [r["routing"][section][k] for k in ("semantic", "guarded")]
            lines.append(
                f"|{MODELS[m]}|{s['false_reuse']} → {g['false_reuse']} / {g['independent_pairs']}|{s['correct_nonexact_reuse']} → {g['correct_nonexact_reuse']} / {g['reusable_pairs']}|{pct(s['audio_fraction'])} → {pct(g['audio_fraction'])}|"
            )
    lines += [
        "",
        "## 路由條件拆解（探索性）",
        "",
        "七輪平均正確率（%）。單獨使用一個條件的比較在分析時加入。",
        "",
        "|模型|舊路由|只檢查極性|只檢查兩個選項排列是否一致|兩條件兼用|保守減精確比對，百分點 [95% 區間]|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m, r in results.items():
        a = r["seven"]
        vals = [
            pct(a[k][0])
            for k in (
                "axis/semantic",
                "polarity_only",
                "agreement_only",
                "axis/guarded",
            )
        ]
        lines.append(
            "|"
            + "|".join([MODELS[m]] + vals + [diff(a["axis/guarded minus axis/exact"])])
            + "|"
        )
    lines += [
        "",
        "以同一條極性規則回放上一批 192 段、48 組的已保存輸出。兩批的規則拆解均為探索性。",
        "",
        "|模型|上批七輪舊路由 %|上批只檢查極性 %|上批配對差，百分點 [95% 區間]|本批四個新問句舊路由 → 只檢查極性 %|",
        "|---|---:|---:|---:|---:|",
    ]
    for m, r in results.items():
        v = r["prior_polarity_exploratory"]
        a = r["novel"]
        lines.append(
            f"|{MODELS[m]}|{pct(v['semantic'][0])}|{pct(v['polarity'][0])}|{diff(v['delta'])}|{pct(a['axis/semantic'][0])} → {pct(a['polarity_only'][0])}|"
        )
    lines += [
        "",
        "原事件與換題事件的抽樣次數見 [selection.json](selection.json)。完整結果另列逐一排除某種原事件或換題事件後的原題配對差，作為探索性敏感度分析。這是保留事件詞彙內的新上傳者驗證，沒有涵蓋新的語言或開放式對話。新問句在看本輪預測前撰寫，事件沿用同樣名詞，句型依來源組交替。檔案與上傳者排除反映本專案使用過的資料，基礎模型預訓練清單未知。",
        "",
        "[預先固定的協定](protocol.txt) · [路由實作](policy.py) · [全部成對區間](summary.json) · [單卡重現](run.sh)",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    clips = load(OUT / "manifest.json")
    audit_sources(clips)
    results = {name: analyze(name, clips) for name in MODELS}
    (OUT / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    report(results, clips)

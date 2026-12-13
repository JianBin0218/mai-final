"""Replay a chronological per-topic answer cache on verified standalone acoustic reads."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from analyze import D, MODELS, load, sha

for folder in ("natural_dialog", "adaptive_route", "topic_tracker"):
    sys.path.insert(0, str((D.parent / folder).resolve()))
from common import transcript
from routing import Router
from tracker import Tracker, inverted


def replay(model, source, clips, first_bits):
    weights = json.loads((D.parent / "adaptive_route/weights.json").read_text())
    router = Router(weights, model)
    outputs = []
    for (cid, seed), group in source.groupby(["id", "seed"]):
        clip = clips[cid]
        question = clip["writer"]
        first = first_bits[cid]["opus_native"]
        scale = router.fit["scale"][str(seed)]
        margin = scale if first else -scale
        state = Tracker()
        state.observe(question, first)
        history = [(question, first)]
        for row in group.sort_values("turn").itertuples():
            full, ref, _, negative, fired, _ = state.resolve(row.raw)
            assert full == row.full and bool(row.rewrite) == fired
            assert (pd.isna(row.antecedent) if ref is None else row.antecedent == ref)
            original = router.decide(question, full, margin, seed)[0]
            assert original == row.branch
            if original == "audio":
                assert transcript([], full) == transcript([], row.active)
            else:
                assert row.answer == int(bool(first) ^ (original == "opposite"))

            hit = fired and ref is not None
            if hit:
                assert 0 <= ref < len(history)
                old_query, previous = history[ref]
                answer = int(bool(previous) ^ negative ^ inverted(old_query))
            else:
                # Matched clip, utterance and standalone prompt, independent of the new history.
                answer = int(row.answer)
            state.observe(row.raw, answer)
            history.append((row.raw, answer))
            outputs.append(dict(model=model, id=cid, room=row.room, seed=seed, turn=row.turn,
                                kind=row.kind, role=row.role, context=row.context, negative=row.negative,
                                truth=row.truth, baseline=row.answer, cache=answer, hit=int(hit),
                                ref=ref, baseline_reads=int(original == "audio"),
                                cache_reads=int(original == "audio" and not hit)))
    return pd.DataFrame(outputs)


def main():
    inputs = json.loads((D / "frozen.json").read_text())
    assert all(sha(Path(path)) == seal for path, seal in inputs.items())
    manifest = json.loads((D / "manifest.json").read_text())
    clips = {c["id"]: c for c in manifest}
    frames = []
    for model in MODELS:
        source = load(model, manifest)
        arm = source[source.arm == "symbolic_full_only"]
        first = json.loads((D / model / "headers.json").read_text())
        frames.append(replay(model, arm, clips, first))
    f = pd.concat(frames, ignore_index=True)
    assert len(f) == 3 * 3 * 120 * 7
    positive = f[(f.role == 1) & (f.context == 1) & (f.negative == 0)]
    assert positive.cache.eq(positive.baseline).all()
    f.to_csv(D / "topic_cache_turns.csv", index=False)
    f["accuracy_delta"] = 100 * ((f.cache == f.truth).astype(int) - (f.baseline == f.truth).astype(int))
    f["read_delta"] = 100 * (f.cache_reads - f.baseline_reads)
    rows = []
    rooms = sorted(f.room.unique())
    draws = np.random.default_rng(509174).integers(len(rooms), size=(20000, len(rooms)))
    for model, data in f.groupby("model", sort=False):
        b = data[(data.role == 1) & (data.context == 1)]
        for scope, z in [("all", data), ("B", b), ("positive_B", b[b.negative == 0]),
                         ("negative_B", b[b.negative == 1])]:
            old_ok = z.baseline == z.truth
            new_ok = z.cache == z.truth
            reread = z.hit.eq(1) & z.baseline_reads.eq(1)
            row = dict(model=model, scope=scope, observations=len(z),
                       positions=len(z[["id", "turn"]].drop_duplicates()),
                       baseline_accuracy=100 * old_ok.mean(), cache_accuracy=100 * new_ok.mean(),
                       baseline_read_pct=100 * z.baseline_reads.mean(),
                       cache_read_pct=100 * z.cache_reads.mean(), hits=z.hit.sum(),
                       eligible_cached_wrong=(reread & ~new_ok).sum(),
                       fixed_by_reread=(reread & ~new_ok & old_ok).sum(),
                       eligible_cached_right=(reread & new_ok).sum(),
                       lost_by_reread=(reread & new_ok & ~old_ok).sum())
            for metric in ("accuracy_delta", "read_delta"):
                groups = z.groupby("room")[metric].agg(["sum", "count"]).reindex(rooms).fillna(0)
                means = groups["sum"].to_numpy()[draws].sum(1) / groups["count"].to_numpy()[draws].sum(1)
                row[metric] = z[metric].mean()
                row[metric + "_lo"], row[metric + "_hi"] = np.quantile(means, [.025, .975])
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(D / "topic_cache_summary.csv", index=False)
    lines = ["# 直接快取每個話題第一次的答案", "",
             "同一段對話中，還原器能找到先前回合時，直接取其原答，依問句的肯否取反。其餘回合以同一原生首答封包、路由及獨立完整問句作答。逐題核對輸入後重播模型的確切輸出。此比較計算聲學讀取次數，未實測新策略的毫秒數。三個 seed 重用同一批 120 段錄音。", "",
             "|第二聲音，三個 seed|原方法 → 每話題快取準確率 %|差異，百分點 [95%]|聲學讀取率 %|重聽救回快取錯答|重聽失去快取正答|",
             "|---|---:|---:|---:|---:|---:|"]
    for r in result[result.scope == "B"].itertuples():
        lines.append(f"|{MODELS[r.model]}|{r.baseline_accuracy:.1f} → {r.cache_accuracy:.1f}|"
                     f"{r.accuracy_delta:+.1f} [{r.accuracy_delta_lo:+.1f}, {r.accuracy_delta_hi:+.1f}]|"
                     f"{r.baseline_read_pct:.1f} → {r.cache_read_pct:.1f}|"
                     f"{r.fixed_by_reread}/{r.eligible_cached_wrong}|{r.lost_by_reread}/{r.eligible_cached_right}|")
    negative = result[result.scope == "negative_B"].set_index("model")
    assert (result[result.scope == "positive_B"].accuracy_delta == 0).all()
    gains = "、".join(f"{negative.loc[m, 'accuracy_delta']:+.1f}" for m in MODELS)
    lines += ["", f"肯定問法下，兩策略逐題作答相同。整體淨增益均來自否定問法，三模型分別為 {gains} 個百分點。整場七個追問中，新策略均有兩次聲學讀取，比例為 28.6%。"]
    lines += ["", "區間以 16 個房間作成對重抽。救回與失去的分母只計兩策略分別取快取及重聽的回合。這項對照需要能存取過往的實際回答。判定回合只用已見的話語、指涉與肯否。", "",
              "[全體及肯否分層](topic_cache_summary.csv) · [逐題輸出](topic_cache_turns.csv) · [補充分析協定](topic_cache_protocol.txt)"]
    (D / "TOPIC_CACHE.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()


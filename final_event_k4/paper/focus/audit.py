"""Read-only checks of prior studies, plus an independent replay of the linked analysis."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from linked import AX, D, DOMAINS, K, M, MODELS, Q, SEEDS, digest, read, verify, write
from stats import ci, verify_scores, units

PANEL = K / "model_panel"
PANEL_NAMES = {"qwen": "Qwen2-Audio", "dasheng": "MiDashengLM-7B",
               "voxtral": "Voxtral-Mini-3B-2507", "meralion": "MERaLiON-2-3B",
               "phi": "Phi-4-multimodal", "salmonn": "SALMONN-7B", "ultravox": "Ultravox-v0.5-1B",
               "granite": "Granite-Speech-3.3-2B", "gemma3n": "Gemma-3n-E4B-it"}


def load_module(p):
    sys.path.insert(0, str(p.parent.resolve()))
    spec = spec_from_file_location(p.stem, p)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


behavior = load_module(K / "cross_model/analyze.py")
neutral = load_module(K / "axis_neutral/analyze.py")
formats = load_module(K / "answer_format/measure.py")


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)


def check_sources(waves):
    load_module(K / "check_splits.py").main()
    data = read(K / "confirm/manifest.json")
    items = data["dev"] + data["test"]
    assert len({r["uploader"] for r in items}) == len({r["id"] for r in items}) == 192
    ids = {str(s["src_file"]) for groups in read(K / "groups.json").values() for g in groups for s in g}
    assert len(ids) == 320 and not ids.intersection(str(c["id"]) for c in items)
    assert read(Q / "provenance.json")["manifest_sha256"] == digest(Q / "manifest.json")
    labels = {q["stem"] for c in read(K / "clips.json")["train"] for q in c["questions"]}
    assert all(c["writer"] in labels and c["followup"] not in labels for c in items)
    assert len(data["test"]) == 144
    urban = read(Q / "urban/verification.json")
    for name in ("protocol.txt", "manifest.json", "metadata.csv"):
        assert urban[Path(name).stem + "_sha256"] == digest(Q / "urban" / name)
    for seed in SEEDS:
        assert urban["seed_scores_sha256"][str(seed)] == digest(Q / "urban" / f"scores-{seed}.csv")
    urban_ids = {str(u["fsID"]) for g in read(Q / "urban/sources.json") for u in g}
    assert len(urban_ids) == 160 and not urban_ids.intersection(str(c["id"]) for c in items)
    assert read(M / "dev_result.json")["pass"]
    if waves:
        waveform = read(K / "waveform_sha256.json")
        paths = {**waveform["esc"], **waveform["desed"], **{c["path"]: c["sha256"] for c in items}}
        assert len(paths) == 640
        primary = [c for c in read(Q / "urban/manifest.json") if c["db"] == 0]
        paths.update({c["path"]: waveform["urban"][c["path"]] for c in primary})
        assert len(paths) == 800 and all(digest(Path(p)) == sha for p, sha in paths.items())
        print("Checked 800 waveforms by SHA-256, including the 160 equal-level Urban mixtures.")
    return data


def reference_behavior(m, domain):
    """Compute paired accuracies and the explicit first-prediction cache from logits."""
    model = PANEL_NAMES[m]
    folder = M if m == "dasheng" else K / "cross_model" if m == "phi" else PANEL / m
    frames = []
    for s in SEEDS:
        if m == "qwen":
            raw = behavior.scores(model, s, domain, False)
            g = behavior.group_scores(model, s, domain, False)
        else:
            raw = pd.read_csv(folder / str(s) / "writer.csv")
            raw = raw[raw.dataset == domain]
            g = behavior.group_scores(model, s, domain, False, raw=raw)
        old = raw[raw["mode"] == "matched"].copy()
        old["copied"] = old.pred_yes.eq(old.other_truth)
        # To score B under copying, hold writer A's truth fixed as B changes.
        pairs = old.groupby(["group", "target", "truth", "layout"])
        assert pairs.other_truth.nunique().eq(2).all() and pairs.size().eq(2).all()
        g["copy_pair"] = pairs.copied.all().groupby("group").mean()
        frames.append(g)
    if m == "qwen":
        full = behavior.group_scores(model, 17, domain, True)
    else:
        raw = pd.read_csv(folder / "17/full.csv")
        full = behavior.group_scores(model, 17, domain, True, raw=raw[raw.dataset == domain])
    avg = sum(frames)/len(frames)
    avg["matched_minus_redirect"] = avg.matched_pair - avg.redirect_pair
    avg["full_pair"] = full.matched_pair
    if m == "qwen" and domain in DOMAINS:
        metrics = read(Q / "summary.json")[domain]["metrics"]
        for policy, name in [("blind", "blind"), ("targeted", "paraphrase")]:
            scores = []
            for seed in SEEDS:
                r = pd.read_csv(Q / "results" / str(seed) / (domain + "-" + policy + ".csv"))
                a = r[r["mode"] == ("base" if policy == "blind" else name)].copy()
                a["ok"] = a.pred_yes.eq(a.truth)
                assert len(a) == 512 and a.pred_yes.eq((a.B > a.A) == a.layout.astype(bool)).all()
                scores.append(a.groupby(["group", "target", "other_truth", "layout"]).ok.all().groupby("group").mean())
            avg[name] = sum(scores) / len(scores)
            same(avg[name].mean(), metrics["blind" if policy == "blind" else "targeted_paraphrase"]["paired"]["estimate"])
        same(avg.copy_pair.mean(), metrics["targeted_copy"]["paired"]["estimate"])
    vals = behavior.ci(avg, domain)
    if m in MODELS:
        previous = read(M / "results.json")[domain][model]
        for k in previous["writer"]:
            for stat, v in previous["writer"][k].items():
                same(vals[k][stat], v)
        same(vals["full_pair"]["estimate"], previous["full_audio"]["matched_pair"]["estimate"])
    return {k: [r["estimate"], r["low"], r["high"]] for k, r in vals.items()}


def verify_edits(m):
    external = m not in MODELS
    folder = PANEL / "axis" if external else AX
    old = read(folder / "summary.json")[m]
    frames = []
    for s in SEEDS:
        data, half = verify(m, s, folder, panel=external)
        same(half, old["half_cosines"][str(s)])
        frames.append(data[data.question == "followup"])
    result = {}
    for domain, a in pd.concat(frames).groupby("domain"):
        expected = old["domains"][domain]["estimates"]
        a = a.copy()
        a["toward"] = ((a.B > a.A) == a.layout.astype(bool)) != a.old
        a["coordinate_accuracy"] = (a.coordinate > 0) == a.old
        b = a.groupby(["seed","group","arm"]).toward.mean().unstack()
        for base in ("sham", "original"):
            b["transplant_minus_" + base] = b.transplant - b[base]
        b = b.add_prefix("followup_").add_suffix("_toward")
        for k in ("coordinate_accuracy", "relative_edit"):
            b[k] = a.groupby(["seed","group"])[k].mean()
        result[domain] = ci(b)
        for k, v in result[domain].items():
            same(v, expected[k])
    return result


def fsd_controls(m, items):
    frames, test, generated = [], [], []
    for seed in SEEDS:
        verify_scores(K / "confirm" / m, seed)
        frames.append(neutral.load(m, seed, items["test"]))
        test.append(pd.read_csv(K / "confirm" / m / f"{seed}.csv", dtype={"id": str}))
        generated.append(formats.read(m, "test", seed, ["direct", "naming"]))
    original = read(K / "axis_neutral/summary.json")[m]
    arms = {a: neutral.summarize_arm(v) for a, v in pd.concat(frames).groupby("arm")}
    for base in ("writer", "sham"):
        arms["centered_minus_" + base] = arms["centered"] - arms[base]
    for a, b in arms.items():
        for k, v in ci(b).items():
            same(v, original["estimates"][a][k])
    assert not original["recovered"] and not original["practical"]
    clean = read(K / "confirm/summary.json")[m]
    assert clean["gate"]["passed"]
    for a, b in pd.concat(test).groupby("arm"):
        for k, v in ci(units(b)).items():
            same(v, clean["estimates"][a][k])
    gen = read(K / "answer_format/summary.json")[m]["test"]
    for name, f in pd.concat(generated).groupby("fmt"):
        by_arm = {a: formats.groups(b) for a, b in f.groupby("arm")}
        d = formats.agreement_interval(by_arm["transplant"] - by_arm["sham"])
        same(d, gen[name]["estimates"]["transplant_minus_sham"]["agreement"])
        if name == "direct":
            assert f.valid.all()
        else:
            same(by_arm["original"].neither.mean(), gen[name]["estimates"]["original"]["neither"][0])
    return dict(native=clean["estimates"], center=original["estimates"],
                generation={k: v["estimates"] for k, v in gen.items()})

def check_adapters():
    """Audit the original matched-budget control without changing its files."""
    root = K / "repair"
    saved = read(root / "summary.json")["ESC"]
    effects, preference = {}, {}
    for model in MODELS:
        frames = {k: [] for k in ("original", "writer", "reader")}
        for seed in SEEDS:
            path = root / model / str(seed)
            rows = pd.read_csv(path / "scores.csv")
            rows = rows[rows.dataset == "ESC"]
            pivot = rows.pivot(index=["path", "target", "mode", "layout"],
                               columns="arm", values="latent_hash")
            assert len(pivot) == 128 * 2 * 2 * 2 and pivot.original.eq(pivot.reader).all()
            metadata = []
            for arm in frames:
                if arm != "original":
                    md = read(path / (arm + ".json"))
                    assert (md["model"], md["seed"], md["side"], md["steps"]) == (model, seed, arm, 384)
                    assert md["protocol"] == digest(root / "protocol.txt")
                    assert md["checkpoint"] == digest(path / (arm + ".pt"))
                    assert md["source"] == read(AX / model / str(seed) / "audit.json")["source"]
                    metadata.append([md[k] for k in ("layers", "schedule", "parameters")])
                frames[arm].append(behavior.group_scores(
                    model, seed, "ESC", False, raw=rows[rows.arm == arm]))
            assert metadata[0] == metadata[1]
        means = {k: sum(v) / len(v) for k, v in frames.items()}
        effects[model] = {}
        for arm in frames:
            compare = arm if arm == "original" else arm + "_minus_original"
            table = means[arm] if arm == "original" else means[arm] - means["original"]
            values = behavior.ci(table[["matched_pair", "redirect_pair"]], "ESC")
            for k, v in values.items():
                for key, x in v.items():
                    same(x, saved[model][compare][k][key])
            if arm != "original":
                joint = values["matched_pair"]["low"] >= -.05 and values["redirect_pair"]["low"] > 0
                assert not joint and not saved[model][compare]["passes_joint_endpoint"]
            effects[model][compare] = {k: [v["estimate"], v["low"], v["high"]] for k, v in values.items()}
        preference[model] = means["reader"] - means["writer"]
    interaction = behavior.ci(preference["qwen"] - preference["dasheng"], "ESC")["redirect_pair"]
    for k, v in interaction.items():
        same(v, saved["Qwen_minus_MiDasheng_reader_preference"]["redirect_pair"][k])
    effects["interaction"] = [interaction[k] for k in ("estimate", "low", "high")]
    return effects


def linked_replay():
    """Cross-check via independent, integer counts and fresh joins to the source files."""
    proof = read(D / "linked.json")
    for p, sha in proof["inputs"].items():
        assert digest(Path(p)) == sha
    for p, sha in proof["tables"].items():
        assert digest(D / p) == sha
    df = pd.read_csv(D / "linked.csv", float_precision="round_trip")
    assert len(df) == 1848
    stats = {}
    for (domain, model), a in df.groupby(["domain", "model"]):
        name = domain + "/" + model
        e = proof["results"][name]["estimates"]
        truth = a.new.values
        n0 = np.column_stack([a.original_0, a.original_1])
        n1 = np.column_stack([a.transplant_0, a.transplant_1])
        r0 = a.ridge.to_numpy() > 0
        edited = a.ridge + a.weight_dot_axis*a["shift"]
        same(edited, a.transplanted)
        r1 = edited.to_numpy() > 0
        same(a.ridge - a.weight_dot_axis*a.coordinate, a.centered)
        same(n0.shape, (len(a), 2))
        changed = np.count_nonzero(n0-n1)
        flips = int(np.count_nonzero(r0 ^ r1))
        same(changed/n0.size, e["native_flip"][0])
        same(flips/len(a), e["ridge_flip"][0])
        same((changed-2*flips)/n0.size, e["flip_gap"][0])
        same((r1 == truth).mean(), e["transplanted_acc"][0])
        same((r0 == truth).mean(), e["ridge_acc"][0])
        donor = 1 - a.old.to_numpy()
        same((n1 == donor[:, None]).mean() - (n0 == donor[:, None]).mean(), e["native_toward"][0])
        same((r1 == donor).mean() - (r0 == donor).mean(), e["ridge_toward"][0])
        # Re-express the planned complementary-pair metric on the exact linked subset.
        # This verifies that a low flip rate does not merely describe constant answers.
        pairs = a[["group","seed","writer","old","new"]].copy()
        for field in ["original_0", "original_1", "ridge", "centered", "transplanted", "pooled"]:
            pairs[field] = a[field].gt(0).eq(a.new)
        group = pairs.groupby(["group","seed","writer","old"])
        assert group.size().eq(2).all() and group.new.nunique().eq(2).all()
        scores = group.all().drop(columns="new")
        scores["native"] = (scores.original_0.astype(float) + scores.original_1.astype(float)) / 2
        paired = scores.mean().to_dict()
        stats[name] = dict(native_flips=changed, native_total=n0.size, ridge_flips=flips,
                           ridge_total=len(a), paired=paired)
    return stats


def run():
    if not __debug__:
        raise RuntimeError("Checks require Python assertions enabled")
    inputs = check_sources("--waves" in sys.argv)
    result = dict(behavior={}, transplant={}, fsd={}, counts=linked_replay(), adapters=check_adapters())
    card = pd.read_csv(PANEL / "scorecard.csv").set_index("model")
    assert set(card.index) == set(PANEL_NAMES.values())
    for m, label in PANEL_NAMES.items():
        domains = ("ESC", "DESED", "Urban0") if m in MODELS else ("ESC",)
        vals = {domain: reference_behavior(m, domain) for domain in domains}
        result["behavior"][m] = vals
        edits = verify_edits(m)
        result["transplant"][m] = edits
        for k in ("full_pair", "matched_pair", "redirect_pair"):
            same(vals["ESC"][k][0], card.loc[label, "esc_" + k])
        same(edits["ESC"]["followup_transplant_minus_sham_toward"][0],
             card.loc[label, "axis_esc_shift_vs_sham"])
        if m in MODELS:
            result["fsd"][m] = fsd_controls(m, inputs)
        print("Verified", label, flush=True)
    write(D / "evidence.json", result)


if __name__ == "__main__":
    run()

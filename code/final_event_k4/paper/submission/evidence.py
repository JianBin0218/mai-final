"""Rebuild the course paper from the archived evaluations. No model calls."""
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "reuse"
PAPER = HERE.parent / "reuse"
BUILD = HERE / "build"
MODELS = {"qwen": "Qwen", "dasheng": "MiDashengLM"}
M, P, SINGLE = "match_pair", "redirect_pair", "redirect"
numbers = {}
inputs = {}


def data(path):
    v = path.read_bytes()
    inputs[path.relative_to(STUDY.parent).as_posix()] = hashlib.sha256(v).hexdigest()
    return json.loads(gzip.decompress(v) if path.suffix == ".gz" else v)


@lru_cache(maxsize=None)
def result(model, stage="results"):
    return data(STUDY / model / (stage + ".json"))


def output(name, lines):
    (BUILD / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(v, digits=2, sign=False):
    q = Decimal(str(v)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)
    return ("+" if sign and q > 0 else "") + str(q)


def define(key, value):
    assert key not in numbers
    numbers[key] = value


def row(*fields):
    return " & ".join(fields) + r" \\"


def rate(x, method, metric=P):
    return fmt(x["summary"][method][metric]["mean"])


def delta(x, key, metric=P):
    return x["contrasts"][key][metric]


def interval(stat, kind="groups", digits=2, sign=True):
    lo, hi = stat[kind]
    return (r"$" + fmt(stat["mean"], digits, sign) + r"\;[" + fmt(lo, digits)
            + r",\, " + fmt(hi, digits) + r"]$")


def check_binary(x, method, kind="groups"):
    diff = x["contrasts"][method + "-matched"]
    assert abs(x["summary"][method][P]["mean"] - x["summary"][method][M]["mean"]) < 1e-8
    for key in [M, P]:
        actual = x["summary"][method][key]["mean"] - x["summary"]["matched"][key]["mean"]
        assert abs(actual - diff[key]["mean"]) < 1e-8
    ok = (diff[P][kind][0] > 0 and diff[M][kind][0] >= -5
          and x["summary"][method][SINGLE][kind][0] > 50)
    assert ok == x["tests"][method][kind]["passed"]
    return r"\good{Yes}" if ok else r"\loss{No}"


def case():
    """The first two sequential clips, Qwen fit 17, option A = yes."""
    e = data(PAPER / "envelopes.json")
    assert e["step_ms"] == 50 and e["scaling"] == "100 sqrt(RMS/max RMS in quartet)"
    g = e["groups"][0]
    clips = data(STUDY / "rendered.json")["familiar"][0]["clips"][::2]
    assert [c["wave"] for c in clips] == g["signals"]
    assert [c["slots"] for c in clips[:2]] == [[0, 2], [0, 3]]
    assert all(c["timing"] == "seq" and c["stems"] == [
        "Can you hear someone laughing?", "Can you hear a train?",
        "Can you hear typing on a keyboard?", "Can you hear an engine running?",
    ] for c in clips)
    assert g["segments"][0][0] == g["segments"][1][0]
    assert g["segments"][0][1] != g["segments"][1][1]
    traces = g["bars"][:2]
    assert traces[0][:105] == traces[1][:105] and not any(traces[0][100:105])
    lines = []
    for bars, y, color in zip(traces, (119, 86), ("teal", "orange")):
        assert len(bars) == 205
        for i, h in enumerate(bars):
            assert 0 <= h <= 100
            x = 35 + (i + .5) * 200 / len(bars)
            if h:
                lines.append(r"\draw[%s,line width=.68pt] (%.2f,%.2f)--(%.2f,%.2f);"
                             % ("navy" if i < 100 else color, x, y - h / 10, x, y + h / 10))
    output("case_signal", lines)

    logs = []
    for stage in ("encode", "decode"):
        path = STUDY / "qwen" / stage
        manifest = path / "complete.json"
        part = path / "familiar-00.json.gz"
        ref = data(manifest)
        assert inputs[manifest.relative_to(STUDY.parent).as_posix()] == result("qwen")["input"][stage]
        logs.append(data(part))
        assert inputs[part.relative_to(STUDY.parent).as_posix()] == ref["files"][part.name]
    assert logs[0]["packets"] == logs[1]["packets"]
    old, new = [r["clips"][::2] for r in logs]
    assert [q["wave"] for q in old] == g["signals"]
    answers = [[q["matched"][0][j][2][0] for q in old[:2]] for j in (0, 1)]
    answers.append([q["cross"][0][2][2][0] for q in new[:2]])
    for j in range(2):
        early = [q["cross"][0][j][2][0] for q in new[:2]]
        assert [a >= b for a, b in early] == [a >= b for a, b in answers[j]]
    cells = [[a >= b for a, b in values] for values in answers]
    assert cells == [[True, True], [False, False], [True, False]]
    lines = []
    for y, values in zip((33, 20, 7), cells):
        for x, v, gold in zip((181, 219), values, (True, False)):
            fill, text = ("pale", "teal") if v == gold else ("peach", "orange")
            lines.append(r"\fill[%s,rounded corners=2pt] (%d,%.1f) rectangle (%d,%.1f);"
                         % (fill, x - 14, y - 5.5, x + 14, y + 5.5))
            lines.append(r"\node[text=%s,font=\figtext\bfseries] at (%d,%d) {%s};"
                         % (text, x, y, "Yes" if v else "No"))
    output("case_answers", lines)


def main_tables():
    initial, later, binary, words = [], [], [], []
    for subset, label, size in [("familiar_seq", "Familiar", 80), ("unseen_seq", "Withheld", 64)]:
        if initial:
            initial.append(r"\midrule")
        for m, name in MODELS.items():
            x = result(m)["conditions"][subset]
            method = x["policy"]
            assert method == ("rebind" if m == "qwen" else "direct") and x["n"] == size
            initial.append(row(label + f" ({size})" if m == "qwen" else "", name,
                               rate(x, "matched", M), rate(x, "matched"), rate(x, method),
                               interval(delta(x, method+"-matched", M)),
                               interval(delta(x, method+"-matched")),
                               rate(x, method, SINGLE), check_binary(x, method)))
            if subset == "familiar_seq":
                define(m+"/gain", interval(delta(x, "rebind-q4_early")))
                define(m+"/timing", fmt(delta(x, "rebind-q4_early")["mean"]))
                define(m+"/old", rate(x, "matched"))
                define(m+"/new", rate(x, method))
                define(m+"/retained", interval(delta(x, method+"-matched", M)))
                define(m+"/primary", interval(delta(x, method+"-matched")))
                define(m+"/early", rate(x, "q4_early"))
                define(m+"/rebind", rate(x, "rebind"))
                assert check_binary(x, method, "crossed") == r"\good{Yes}"
            if subset == "unseen_seq" and m == "qwen":
                define("loss", interval(delta(x, method+"-matched", M)))
    for m, name in MODELS.items():
        if later:
            later.append(r"\midrule")
        for test, label, size in [("repeat", "Repeat", 128), ("novel", "New", 64)]:
            x = result(m, "followup_results")["conditions"][test]
            assert x["n"] == size
            assert check_binary(x, "adaptive") == r"\good{Yes}"
            later.append(row(name if test == "repeat" else "", label + f" ({size})",
                             rate(x, "matched", M), rate(x, "matched"),
                             rate(x, "frame"), rate(x, "uniform"), rate(x, "adaptive"),
                             rate(x, "opus"), interval(delta(x, "adaptive-matched", M)),
                             interval(delta(x, "adaptive-matched"))))
            define(m+"/"+test+"/vsframe", interval(delta(x, "adaptive-frame")))
            if m == "qwen":
                rec = result(m, "pair_recovery")["cohorts"][test]
                stats = rec["methods"]["adaptive"]
                c = stats["counts"]
                assert rec["trials"] == size * 8 * 2 * 6
                assert c["restored_ordered"] + c["restored_unordered"] == c["restored"]
                changes = (c["restored"] - c["displaced"], c["other_gain"] - c["other_loss"])
                for key, count in zip(("old_effect", "other_effect", "net"), (*changes, sum(changes))):
                    val = stats["effects"][key]["mean"]
                    assert abs(count * 100 / rec["trials"] - val) < 1e-8
                assert abs(val - delta(x, "adaptive-frame")["mean"]) < 1e-8
                for key in ("opportunities", "restored", "displaced", "restored_unordered"):
                    define(test+"/"+key, format(c[key], ","))
        x = result(m, "field_results")
        assert x["n"] == 80
        binary.append(row(name, rate(x, "matched", M), rate(x, "matched"), rate(x, "frame"),
                          rate(x, "half"), rate(x, "adaptive"), rate(x, "selective"), rate(x, "opus"),
                          interval(delta(x, "selective-matched", M)), interval(delta(x, "selective-matched"))))
        x = result(m, "reply_results")["conditions"]["primary"]
        assert x["questions"] == 328
        words.append(row(name, *(rate(x, key, "any") for key in
                                ("matched", "text", "swap_adaptive", "frame", "opus", "full", "adaptive")),
                         interval(delta(x, "adaptive-full", "any")),
                         interval(delta(x, "adaptive-opus", "any"))))
    for table, lines in [("test", initial), ("fresh", later), ("live", binary), ("shortanswer", words)]:
        output(table+"_rows", lines)




def check_bounds():
    """Exhaust both row orientations and every binary pair of 2x2 grids."""
    from itertools import product

    maxima = {}
    for yes_first in (False, True):
        follow = (yes_first, yes_first, not yes_first, not yes_first)
        reverse = tuple(not x for x in follow)
        for v in product((False, True), repeat=8):
            a, b = v[:4], v[4:]
            f = (int(a == follow) + int(b == follow)) / 2
            r = (int(a == reverse) + int(b == reverse)) / 2
            u = int(f == r == .5)
            successes = sum(x == (j % 2 == 0) and y != x for j, (x, y) in enumerate(zip(a, b)))
            cap = 0
            for i in (0, 2):
                same0, same1 = a[i] == a[i + 1], b[i] == b[i + 1]
                cap += 2 - same0 - same1 + int(same0 and same1 and a[i] != b[i])
            assert successes <= cap <= 4*(1-f-r+u/2) <= 4*(1-max(f,r)) <= 4*(1-abs(f-r))
            maxima[f, r] = max(maxima.get((f, r), 0), successes)
    assert maxima == {(1, 0): 0, (0, 1): 0, (.5, .5): 2, (.5, 0): 2, (0, .5): 2, (0, 0): 4}


def audit_primary():
    """Compare estimates, integer recount and full empirical bootstrap decisions."""
    receipt = data(STUDY / "primary_receipt.json")
    exact = data(PAPER / "tour" / "exact.json")
    assert receipt["condition"] == exact["condition"] == "familiar_seq"
    assert exact["fits"] == [17, 23, 41, 53, 67, 79]
    for m in MODELS:
        z = result(m)["conditions"]["familiar_seq"]
        who = z["policy"]
        e = exact["models"][m]
        replay = receipt["models"][m]
        assert who == e["method"] == replay["policy"]
        assert e["decision"] == receipt["checks"][m] == dict(groups=True, crossed=True)
        evidence = {
            "matched": z["summary"]["matched"][P], "current": z["summary"][who][P],
            "single": z["summary"][who][SINGLE], "transfer": delta(z, who+"-matched"),
            "retention": delta(z, who+"-matched", M), "timing": delta(z, "rebind-q4_early"),
        }
        for label, item in evidence.items():
            count = e["outcomes"][label]
            assert abs(count["total"] * 100 / count["units"] - item["mean"]) < 1e-8
        for group in ("summary", "contrasts"):
            for method, stats in replay[group].items():
                for measure, check in stats.items():
                    original = z[group][method][measure]
                    for v in ("mean", "groups", "crossed"):
                        a = check[v] if v != "mean" else [check[v]]
                        b = original[v] if v != "mean" else [original[v]]
                        assert len(a) == len(b) and all(abs(i-j) < 1e-8 for i, j in zip(a, b))
        table = result(m, "bounds")["conditions"]["familiar_seq"]
        for arm in ("matched", "q4_early", "rebind", "direct"):
            b = {k:v["mean"] for k,v in table[arm].items() if isinstance(v, dict) and "mean" in v}
            assert abs(b[P] - z["summary"][arm][P]["mean"]) < 1e-8
            assert b[P] <= b["row_ceiling"] <= b["ceiling"] + 1e-8 <= 100-abs(b["S"]) + 2e-8
            assert abs(b[P]+b["both_follow"]+b["both_reverse"]+b["reversed_pair"]-100) < 1e-8
        base = table["matched"]
        cap = base["row_ceiling"]["mean"]
        margin = base[M]["mean"] - cap - 5
        define(m+"/cap", fmt(cap))
        define(m+"/guarantee", fmt(margin))
        assert margin > (51 if m == "qwen" else 45)
        positions = result(m, "position_results")
        assert positions["n"] == 80
        for name in (positions["winner"], "optimal_time_4"):
            assert (check_binary(positions, name) == r"\good{Yes}") == (name == positions["winner"])
        loss = -delta(positions, "optimal_time_4-matched", M)["mean"]
        define(m+"/shortfall", fmt(loss, 1))
        for key, variable in (("matched", "early_ms"), ("q4_"+who, "current_ms")):
            cost = result(m, "latency_summary")
            assert cost["hardware"] == "NVIDIA RTX PRO 5000 Blackwell"
            define(m+"/"+variable, fmt(cost["projected_total_ms"][key]["4"]["median"], 1))
        field = result(m, "field_results")
        define(m+"/humanbytes", fmt(field["transfer"]["saved"]["mean"]))
        define(m+"/swap", rate(field, "swap_selective"))


def supplemental_tables():
    source, timed, coding, partial, costs, humans, checks = [], [], [], [], [], [], []
    effects = data(STUDY / "binding_effects.json")["models"]
    cohorts = [
        ("familiar_seq", "Familiar"),
        ("familiar_overlap", "Familiar, overlap"),
        ("unseen_seq", "Withheld"),
        ("unseen_overlap", "Withheld, overlap"),
        ("home_raw", "Domestic"),
    ]
    for m, name in MODELS.items():
        if source:
            for lines in (source, coding, partial, costs):
                lines.append(r"\midrule")
        for subset, title in cohorts:
            x = result(m)["conditions"][subset]
            arm = x["policy"]
            row_name = name if subset == "familiar_seq" else ""
            decision = check_binary(x, arm)
            assert check_binary(x, arm, "crossed") == decision
            source.append(row(row_name, title, rate(x, "matched"), rate(x, arm),
                              interval(delta(x, arm+"-matched", M), "crossed", 1),
                              interval(delta(x, arm+"-matched"), "crossed", 1),
                              interval(x["summary"][arm][SINGLE], "crossed", 1, False), decision))
        for key, label in [("repeat", "Repeat"), ("novel", "New")]:
            z = result(m, "followup_results")["conditions"][key]
            half = result(m, "prefix_results")["conditions"][key]
            more = result(m, "suffix_results")["conditions"][key]
            assert check_binary(z, "adaptive", "crossed") == r"\good{Yes}"
            for kind in ("groups", "crossed"):
                for x, arm in ((more["task"], "selective"), (half, "planes")):
                    assert check_binary(x, arm, kind) == r"\good{Yes}"
                assert delta(half, "planes-adaptive", M)[kind][0] >= -5
            def change(other, by="groups"):
                return interval(delta(z, "adaptive-"+other), by)
            coding.append(row(name if key == "repeat" else "", label, change("frame"),
                              change("uniform"), change("opus"), change("frame", "crossed")))
            partial.append(transfer_row(name if key == "repeat" else "", label, more["task"],
                                        more["transfer"], "planes"))
        x = result(m, "compact_comparison")
        for arm in ("rebind", "direct"):
            k = "code1_"+arm
            y = delta(x, k+"-opus1_"+arm)
            assert rate(x, k) == rate(result(m)["conditions"]["familiar_seq"], arm)
            costs.append(row(name if arm == "rebind" else "", arm.title(),
                             rate(x, "raw_"+arm), rate(x, "opus1_"+arm), rate(x, k),
                             interval(y), interval(y, "crossed")))
        z = result(m, "field_results")
        humans.append(transfer_row(name, "Human", z, z["transfer"], "half"))
        for kind in ("groups", "crossed"):
            assert z["decisions"][kind]["tests"]["selective"]["passed"]
            assert z["decisions"][kind]["tests"]["half"]["passed"]
            assert z["decisions"][kind]["efficiency"]["passed"] == (m == "dasheng")
        x = result(m, "reply_results")["conditions"]["primary"]
        assert x["files"] == 164 and x["clusters"] == 82
        for kind in ("groups", "crossed"):
            assert x["tests"]["adaptive"][kind]["passed"]
        for title, sample, arm, metric in [("Binary", z, "selective", P),
                                           ("Short", x, "adaptive", "any")]:
            ref = "native" if title == "Binary" else "full"
            checks.append(row(title, name,
                              interval(delta(sample, arm+"-matched", metric), "crossed", 1),
                              interval(delta(sample, arm+"-text", metric), "crossed", 1),
                              interval(delta(sample, arm+"-swap_"+arm, metric), "crossed", 1),
                              interval(delta(sample, arm+"-"+ref, metric), "crossed", 1)))
    for m, name in {**MODELS, "meralion": "MERaLiON", "voxtral": "Voxtral"}.items():
        if timed:
            timed.append(r"\addlinespace[2pt]")
        for cohort, label in [("familiar", "Familiar"), ("unseen", "Withheld")]:
            z = effects[m]["results"][cohort]
            first, timing, net = [z[k]["mean"] for k in ("coding_first", "timing_code", "net")]
            assert abs(first + timing - net) < 1e-8
            assert abs(z["timing_raw"]["mean"] + z["coding_current"]["mean"] - net) < 1e-8
            timed.append(row(name if label == "Familiar" else "", label,
                             fmt(z["raw_bound"]["mean"], sign=True),
                             fmt(first, sign=True), interval(z["timing_code"]),
                             interval(z["timing_code"], "crossed"), interval(z["net"])))
    output("other_rows", source)
    output("decomposition_rows", timed)
    output("codec_rows", coding)
    output("fetch_rows", partial + [r"\midrule"] + humans)
    output("opus_rows", costs)
    output("controls_rows", [checks[0], checks[2], r"\midrule", checks[1], checks[3]])


def transfer_row(name, label, x, t, half):
    return row(name, label, rate(x, half), rate(x, "selective"),
               fmt(t["fetch"]["mean"]), interval(t["saved"], sign=False),
               interval(t["drift"], sign=False), fmt(t["random"]["mean"]),
               interval(t["over_random"]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python checks when rebuilding the paper.")
    BUILD.mkdir(exist_ok=True)
    case()
    main_tables()
    check_bounds()
    audit_primary()
    supplemental_tables()
    output("evidence_numbers", [
        r"\expandafter\def\csname stat/new/%s\endcsname{%s}" % (k, numbers[k]) for k in sorted(numbers)
    ])
    (BUILD / "sources.json").write_text(json.dumps(inputs, sort_keys=True, indent=2) + "\n")
    print(f"Checked the figure, {len(numbers)} values and {len(inputs)} source files.")

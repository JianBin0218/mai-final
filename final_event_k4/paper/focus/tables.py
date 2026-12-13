"""Build all quantitative tables and plot coordinates from the audited study outputs."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINK = json.loads((HERE / "linked.json").read_text())["results"]
HIST = json.loads((HERE / "evidence.json").read_text())
M = {"qwen": "Qwen", "dasheng": "MiDasheng"}
DOM = {"ESC": "ESC-50", "DESED": "DESED", "Urban0": "Urban"}
NAMES = dict(**M, phi="Phi-4-mm", voxtral="Voxtral Mini", meralion="MERaLiON-2",
             salmonn="SALMONN", ultravox="Ultravox", granite="Granite Speech", gemma3n="Gemma 3n")


def pc(v):
    return f"{100 * v:.1f}"


def ci(x):
    return pc(x[0]) + r" \,[" + pc(x[1]) + ", " + pc(x[2]) + "]"


def line(*vals):
    return " & ".join(str(x) for x in vals) + r"\\"


def render():
    data = []
    for d, name in DOM.items():
        for m in M:
            v = HIST["behavior"][m][d]
            data.append(line(name if m == "qwen" else "", M[m],
                             *(pc(v[k][0]) for k in ("full_pair", "matched_pair", "redirect_pair",
                                                      "copy_pair", "repeat"))))
        if d != "Urban0":
            data.append(r"\addlinespace[3pt]")
    yield "behavior", data
    data = []
    for d in ("ESC", "DESED", "FSD50K"):
        for m in M:
            v = HIST["transplant"][m][d]
            data.append(line((DOM.get(d, d) if m == "qwen" else ""), M[m],
                             *(pc(v["followup_" + k + "_toward"][0]) for k in
                               ("original", "sham", "transplant", "donor")),
                             ci(v["followup_transplant_minus_sham_toward"])))
        if d != "FSD50K":
            data.append(r"\addlinespace[3pt]")
    yield "effects", data
    data, chart, log = [], [], []
    i = 0
    for d in ("ESC", "DESED"):
        for m in M:
            k = d + "/" + m
            n = LINK[k]["states_per_seed"]
            a = LINK[k]["estimates"]
            data.append(line(DOM[d] if m == "qwen" else "", M[m], n,
                             *(pc(a[s][0]) for s in ("native_acc", "ridge_acc",
                                                      "transplanted_acc", "centered_acc", "pooled_acc"))))
            cnt = HIST["counts"][k]
            log.append(line(DOM[d] if m == "qwen" else "", M[m],
                            f"{cnt['native_flips']}/{cnt['native_total']}",
                            f"{cnt['ridge_flips']}/{cnt['ridge_total']}",
                            pc(a["sham_flip"][0]), ci(a["flip_gap"])))
            chart.append(r"\rowlabel{" + str(i) + "}{" + M[m] + "}{" + DOM[d] + "}")
            for j, metric in enumerate(("native_flip", "ridge_flip", "native_acc", "ridge_acc")):
                args = [i, j//2, j % 2, *(pc(v) for v in a[metric])]
                chart.append(r"\markCI{" + "}{".join(map(str, args)) + "}")
            i += 1
    yield "linked", data
    yield "counts", log
    yield "chart", chart
    data = []
    for m, name in NAMES.items():
        evidence = HIST["behavior"][m]["ESC"]
        shift = HIST["transplant"][m]["ESC"]["followup_transplant_minus_sham_toward"]
        if m in ("voxtral", "phi", "salmonn", "ultravox", "granite", "gemma3n"):
            name += r"$^{*}$"
        data.append(line(name, *(pc(evidence[k][0]) for k in
                                  ("full_pair", "matched_pair", "redirect_pair", "repeat_minus_independent")),
                         ci(shift)))
    yield "panel", data
    data = []
    for m in M:
        u = HIST["fsd"][m]["center"]
        for arm, title in [("writer", "Intact"), ("sham", "Sham"), ("centered", "Centered")]:
            data.append(line(M[m] if arm == "writer" else "", title,
                             pc(u[arm]["old_agreement"][0]), pc(u[arm]["correct_matched"][0]),
                             ci(u[arm]["correct_followup"])))
        if m == "qwen":
            data.append(r"\addlinespace[3pt]")
    yield "centering", data
    data = []
    with (HERE / "seeds.csv").open() as f:
        raw = list(csv.DictReader(f))
    for r in raw:
        if r["domain"] == "ESC":
            data.append(line(M[r["model"]] if r["seed"] == "17" else "", r["seed"],
                             *(pc(float(r[x])) for x in ("native_flip", "ridge_flip",
                                                         "flip_gap", "centered_acc"))))
    yield "seeds", data
    data = []
    for m in M:
        for arm in ("writer", "reader"):
            c = HIST["adapters"][m][arm + "_minus_original"]
            data.append(line(M[m] if arm == "writer" else "", arm.title(), ci(c["matched_pair"]),
                             ci(c["redirect_pair"])))
    yield "adapters", data


if __name__ == "__main__":
    for key, rows in render():
        (HERE / (key + "_rows.tex")).write_text("\n".join(rows) + "\n")


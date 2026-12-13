"""Put paired gains on the same scale across the two exploratory and one prospective cohort."""

import csv
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from forms import OUT, ROOT, polarity


def read(p):
    return json.loads(p.read_text())


def followon(name):
    prior = ROOT / "route_replication"
    clips = read(prior / "manifest.json")
    f = prior / name
    routes = {(r["source"], r["query"]): r["semantic"] for r in read(f / "routes.json")}
    headers = pd.read_csv(f / "headers.csv", dtype={"id": str})
    headers = headers[headers.arm == "axis"].set_index(["id", "seed"]).yes
    groups = {}
    for a in pd.read_csv(f / "acoustic.csv", dtype={"id": str}).to_dict("records"):
        if a["kind"] not in {
            "exact",
            "old_para",
            "old_absent",
            "new",
            "new_para",
            "new_absent",
            "reference",
        }:
            continue
        base = routes[a["source"], a["query"]]
        guarded = polarity(a["query"], base)
        vals = []
        for seed in (17, 23, 41):
            yes = int(headers.at[(a["id"], seed)])
            scores = []
            for b in [base, guarded]:
                if b == "audio":
                    scores.append(
                        (
                            int(a["split0"] == a["truth"])
                            + int(a["split1"] == a["truth"])
                        )
                        / 2
                    )
                else:
                    scores.append(int((yes ^ int(b == "opposite")) == a["truth"]))
            vals.append(scores[1] - scores[0])
        groups.setdefault(a["group"], []).extend(vals)
    assert len(groups) == len(clips) // 4 and all(
        len(v) == 4 * 7 * 3 for v in groups.values()
    )
    means = np.array([np.mean(v) for _, v in sorted(groups.items())])
    ix = np.random.default_rng(20261221).integers(len(means), size=(10000, len(means)))
    return list(
        map(float, [means.mean(), *np.quantile(means[ix].mean(1), [0.025, 0.975])])
    )


def main():
    previous = read(ROOT / "route_replication/summary.json")
    new = read(OUT / "summary.json")
    rows = []
    for name, y in [("voxtral", 3), ("qwen", 2), ("dasheng", 1)]:
        evidence = previous[name]
        result = new[name]["main"]["axis/polarity minus axis/semantic"]
        second = followon(name)
        ref = evidence["seven"]
        assert (
            abs(second[0] - (ref["polarity_only"][0] - ref["axis/semantic"][0])) < 1e-10
        )
        values = [
            evidence["prior_polarity_exploratory"]["delta"],
            second,
            [result[k] for k in ["mean", "low", "high"]],
        ]
        for source, vec, offset in zip(
            ["fsd192", "fsd76", "desed"], values, [0.22, 0, -0.22]
        ):
            point, low, high = [100 * v for v in vec]
            rows.append(
                dict(
                    model=name,
                    cohort=source,
                    y=y + offset,
                    delta=point,
                    low=low,
                    high=high,
                    minus=point - low,
                    plus=high - point,
                )
            )
    with (OUT / "cohorts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp = ROOT / "tmp/polarity_figure"
    tmp.mkdir(exist_ok=True)
    tex = (OUT / "cohorts.tex").read_text()
    for key in ["fsd192", "fsd76", "desed"]:
        data = "\n".join(
            f"{r['delta']:.5f} {r['y']:.2f} {r['minus']:.5f} {r['plus']:.5f}"
            for r in rows
            if r["cohort"] == key
        )
        tex = tex.replace("%" + key + "%", data)
    (tmp / "cohorts.tex").write_text(tex)
    subprocess.run(
        ["pdflatex", "-interaction=batchmode", "-halt-on-error", "cohorts.tex"],
        cwd=tmp,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    (OUT / "cohorts.pdf").write_bytes((tmp / "cohorts.pdf").read_bytes())


if __name__ == "__main__":
    main()

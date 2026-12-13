"""Paired accuracy differences on the matched direct-listener histories."""

import subprocess
from common import OUT, ROOT, read


def main():
    models = read(OUT / "summary.json")["models"]
    data = []
    labels = {"voxtral": "Voxtral", "qwen": "Qwen2-Audio", "dasheng": "MiDashengLM"}
    for n in models:
        for a, comparison in [
            ("relation", "text only"),
            ("median", "fixed magnitude"),
            ("permuted", "shuffled magnitude"),
        ]:
            v = models[n]["matched"]["delta"]["full minus " + a]
            data.append(
                (labels[n], comparison, *[100 * v[k] for k in ("mean", "low", "high")])
            )
    lo = min(-2.6, min(r[3] for r in data) - 0.5)
    hi = max(2.6, max(r[4] for r in data) + 0.5)
    tex = [
        r"\documentclass[border=6pt]{standalone}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern,tikz}",
        r"\begin{document}\begin{tikzpicture}[x=1.12cm,y=.46cm,font=\small]",
        r"\fill[green!8] (-2,.55) rectangle (2,9.45);",
        r"\draw[gray,dashed] (0,.55) -- (0,9.45);",
        r"\draw[->] (" + str(lo) + r",.5) -- (" + str(hi) + r",.5);",
    ]
    import math

    for t in range(math.ceil(lo), math.floor(hi) + 1):
        tex.append(f"\\draw ({t},.55) -- ({t},.4) node[below] {{{t}}};")
    for i, (name, condition, m, l, h) in enumerate(data):
        y = 9 - i
        tex += [
            f"\\node[anchor=east] at ({lo - 0.07},{y}) {{{name if i % 3 == 0 else ''}\\quad {condition}}};",
            f"\\draw[blue!60!black,thick] ({l},{y}) -- ({h},{y});",
            f"\\fill[blue!60!black] ({m},{y}) circle[radius=2pt];",
        ]
    tex += [
        r"\node at ("
        + str((hi + lo) / 2)
        + r",-1.5) {Full minus comparison, accuracy (percentage points)};",
        r"\end{tikzpicture}\end{document}",
    ]
    temp = ROOT / "tmp/natural_figure"
    temp.mkdir(exist_ok=True)
    (temp / "magnitude.tex").write_text("\n".join(tex))
    subprocess.run(
        ["pdflatex", "-interaction=batchmode", "-halt-on-error", "magnitude.tex"],
        cwd=temp,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    (OUT / "magnitude.pdf").write_bytes((temp / "magnitude.pdf").read_bytes())


if __name__ == "__main__":
    main()

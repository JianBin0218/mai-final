"""Draw the matched accuracy and read-cost comparison for the timed writer seed."""

import json
import subprocess
from pathlib import Path
from tasks import OUT, ROOT


def main():
    results = json.loads((OUT / "summary.json").read_text())["models"]
    tex = [
        r"\documentclass[border=6pt]{standalone}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern,pgfplots}",
        r"\usepgfplotslibrary{groupplots}",
        r"\pgfplotsset{compat=1.17}",
        r"\begin{document}\begin{tikzpicture}",
        r"\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.1cm},width=8cm,height=6cm,xmajorgrids,ymajorgrids,grid style={gray!18},xlabel={Mean read cost / direct read cost},tick label style={font=\small},enlarge x limits=.1,enlarge y limits=.12]",
    ]
    gains = [
        100 * (r["accuracy"]["17"][arm]["mean"] - r["accuracy"]["17"]["listen"]["mean"])
        for r in results.values()
        for arm in ("adaptive", "polarity", "listen")
    ]
    lo, hi = min(gains) - 1, max(gains) + 1
    for mode, title in [
        ("cold", "Single question"),
        ("session", "Eight-question session"),
    ]:
        ylabel = (
            ",ylabel={Accuracy gain from direct read (pp)}" if mode == "cold" else ""
        )
        tex.append(
            r"\nextgroupplot[title={"
            + title
            + "},ymin="
            + f"{lo:.2f},ymax={hi:.2f}"
            + ylabel
            + "]"
        )
        for model, color in [
            ("voxtral", "blue!65!black"),
            ("qwen", "red!65!black"),
            ("dasheng", "teal!80!black"),
        ]:
            r = results[model]
            for arm, marker in [("adaptive", "*"), ("polarity", "triangle*")]:
                x = (
                    r["timing"][mode][arm]["ms"]["mean"]
                    / r["timing"][mode]["listen"]["ms"]["mean"]
                )
                y = 100 * (
                    r["accuracy"]["17"][arm]["mean"]
                    - r["accuracy"]["17"]["listen"]["mean"]
                )
                tex.append(
                    r"\addplot[only marks,mark="
                    + marker
                    + ",color="
                    + color
                    + "] coordinates {("
                    + f"{x:.5f},{y:.5f}"
                    + ")};"
                )
        tex.append(
            r"\addplot[only marks,mark=x,mark size=3pt,black] coordinates {(1,0)};"
        )
    tex += [
        r"\end{groupplot}",
        r"\node[anchor=north,align=center,font=\small] at ([xshift=4cm,yshift=-1.25cm]group c1r1.south) {\textcolor{blue!65!black}{Voxtral}\quad \textcolor{red!65!black}{Qwen2-Audio}\quad \textcolor{teal!80!black}{MiDashengLM}\\Circle: adaptive\qquad Triangle: polarity\qquad Cross: direct};",
        r"\end{tikzpicture}\end{document}",
    ]
    temp = ROOT / "tmp/adaptive_figure"
    temp.mkdir(exist_ok=True)
    (temp / "reads.tex").write_text("\n".join(tex))
    subprocess.run(
        ["pdflatex", "-interaction=batchmode", "-halt-on-error", "reads.tex"],
        cwd=temp,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    (OUT / "accuracy_cost.pdf").write_bytes((temp / "reads.pdf").read_bytes())


if __name__ == "__main__":
    main()

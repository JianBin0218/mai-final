"""Compile the report from numeric summaries and the official CVPR author kit."""

import json
import os
from pathlib import Path
import shutil
import subprocess
from cross_model_table import write_cross_model, write_readout
from replication_table import write_table

HERE = Path(__file__).resolve().parent
TRANSFER = HERE.parent / "query_transfer"
BUILD = HERE / "build"


def load(path):
    return json.loads(path.read_text())


def tables():
    data = load(TRANSFER / "single_clip" / "summary.json")
    urban = load(TRANSFER / "urban" / "summary.json")["0"]["single"]
    domains = [data["ESC"], data["DESED"], urban]
    table = []
    for name, metric in (
        ("Original redirected reader", "native"),
        ("Writer, midpoint readout", "midpoint"),
        ("Writer, ridge readout", "ridge"),
        ("Pooled audio, ridge", "pool"),
    ):
        table.append(
            name
            + " & "
            + " & ".join(f"{100 * x['estimates'][metric][0]:.1f}" for x in domains)
            + r"\\"
        )
    table.append(r"\midrule")
    for name, key in (
        ("Eligible event questions", "trials_per_seed"),
        ("Distinct target labels", "classes"),
    ):
        table.append(name + " & " + " & ".join(str(x[key]) for x in domains) + r"\\")
    header = r"\begin{tabular}{lrrr}\toprule Single-recording accuracy & ESC & Domestic & Urban\\\midrule"
    (BUILD / "single_rows.tex").write_text(
        "\n".join([header, *table, r"\bottomrule\end{tabular}"]) + "\n"
    )
    rank = load(TRANSFER / "urban" / "rank_audit.json")
    table = []
    for label, name in (
        ("car_horn", "Car horn"),
        ("dog_bark", "Dog bark"),
        ("engine_idling", "Idling engine"),
        ("siren", "Siren"),
    ):
        d = urban["by_event"][label]
        table.append(
            f"{name} & {2 * rank[label]['pairs_per_seed']} & {d['ridge'] * 100:.1f} & {d['pool'] * 100:.1f}"
            + r"\\"
        )
    header = r"\begin{tabular}{lrrr}\toprule Target & Trials & Writer ridge & Pooled ridge\\\midrule"
    (BUILD / "class_rows.tex").write_text(
        "\n".join([header, *table, r"\bottomrule\end{tabular}"]) + "\n"
    )


def main():
    BUILD.mkdir(exist_ok=True)
    tables()
    write_table(
        load(TRANSFER / "replication" / "summary.json"), BUILD / "replication.tex"
    )
    third = HERE.parent / "third_model"
    write_cross_model(load(third / "results.json"), load(third / "dev_result.json"), BUILD / "cross_model.tex")
    write_readout(load(third / "readout/summary.json"), BUILD / "readout_models.tex")
    temp = HERE.parent / "tmp"
    temp.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        SOURCE_DATE_EPOCH="1796745600",
        FORCE_SOURCE_DATE="1",
        TZ="UTC",
        TMPDIR=str(temp),
        TEXMFVAR=str(BUILD / "texmf"),
        BIBINPUTS=f".:{HERE}:",
        BSTINPUTS=f".:{HERE}:",
    )
    latex = [
        "pdflatex",
        "-halt-on-error",
        "-interaction=nonstopmode",
        "-output-directory=build",
        "main.tex",
    ]
    for i, command in enumerate((latex, ["bibtex", "build/main"], latex, latex)):
        with (BUILD / f"pass-{i}.out").open("w") as log:
            subprocess.run(
                command,
                cwd=HERE,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    log = (BUILD / "main.log").read_text()
    for msg in (
        "There were undefined references",
        "Citation \x60",
        "Overfull \\hbox",
        "Overfull \\vbox",
    ):
        if msg in log:
            raise RuntimeError("Review typesetting in build/main.log: " + msg)
    shutil.copyfile(BUILD / "main.pdf", HERE / "audio_memory.pdf")
    print("Built", HERE / "audio_memory.pdf")


if __name__ == "__main__":
    main()

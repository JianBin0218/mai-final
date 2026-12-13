"""Build the dialogue paper using the verified per-room and FSD paired summaries."""
import csv
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

from replay_figure import figure
from natural_dialogue import section as natural_section

PAPER = Path(__file__).resolve().parent
BUILD = PAPER / "build"
STUDY = PAPER.parent / "context_transfer"
NAMES = {"qwen": "Qwen2-Audio", "dasheng": "MiDashengLM", "voxtral": "Voxtral"}


def indexed(path, keys):
    with path.open() as source:
        return {tuple(row[key] for key in keys): row for row in csv.DictReader(source)}


def table(caption, heading, rows, columns):
    return "\n".join([
        r"\begin{table*}[t]\centering\small",
        r"\caption{" + caption + "}",
        r"\begin{tabular}{" + columns + r"}\toprule",
        " & ".join(heading) + r"\\\midrule",
        *[" & ".join(row) + r"\\" for row in rows],
        r"\bottomrule\end{tabular}\end{table*}",
    ])


def main():
    BUILD.mkdir(exist_ok=True)
    main_text, supplement = natural_section(PAPER.parent / "evidence_scope")
    (BUILD / "natural_audit.tex").write_text(main_text)
    (BUILD / "natural_supplement.tex").write_text(supplement)
    subprocess.run([sys.executable, str(STUDY / "topic_cache.py")], cwd=PAPER.parent.parent, check=True)
    cached = indexed(STUDY / "topic_cache_summary.csv", ["model", "scope"])
    summary = indexed(STUDY / "summary.csv", ["model", "scope", "arm"])
    contrasts = indexed(STUDY / "contrasts.csv", ["model", "scope", "arm", "base", "metric"])
    fsd = indexed(PAPER.parent / "resolved_reader/by_scope.csv", ["model", "scope"])

    def val(model, scope, arm, key):
        return float(summary[model, scope, arm][key])

    def delta(model, treatment, base):
        return contrasts[model, "B", treatment, base, "accuracy"]

    def interval(row, keys):
        mean, lo, hi = (float(row[k]) for k in keys)
        return f"{mean:+.1f} [{lo:+.1f}, {hi:+.1f}]"

    def triple(treatment, base):
        return ", ".join(f"{float(delta(m, treatment, base)['delta']):+.1f}" for m in NAMES)

    (BUILD / "dialogue_rewrite.tex").write_text(figure(fsd, contrasts, NAMES))
    intervention_rows = []
    cost_rows = []
    for m, name in NAMES.items():
        assert all(int(summary[m, "B", a]["positions"]) == 360 for a in ("full_only", "raw_history"))
        for arm, label in [("raw_history", "Original, with prefix"), ("full_history", "Resolved, with prefix"),
                           ("full_only", "Resolved, standalone")]:
            r = summary[m, "B", arm]
            prior = interval(r, ["prior_effect", "prior_effect_lo", "prior_effect_hi"]) if arm.endswith("history") else "---"
            intervention_rows.append([name, label, f"{float(r['accuracy']):.1f}",
                                      interval(r, ["acoustic_drop", "acoustic_drop_lo", "acoustic_drop_hi"]),
                                      f"{float(r['both_correct']):.1f}", prior])
    for arm, label in [("raw_history", "Original with prefix"), ("full_history", "Resolved with prefix"),
                       ("raw_only", "Original standalone"), ("full_only", "Resolved standalone"),
                       ("always_raw_history", "Always replay original with prefix"),
                       ("always_full_only", "Always replay resolved standalone"),
                       ("symbolic_full_only", "Binary header, resolved standalone")]:
        cost_rows.append([label, *[" / ".join(f"{val(m, 'all', arm, k):.1f}" for k in ("accuracy", "read_pct", "ms")) for m in NAMES]])
    external = [
        table("Interventions on the second event in STARSS23. Accuracy averages three seeds. "
              "The last three columns use seed 17. Swap drop is the change against the original label, "
              "both correct requires correct labels for the original and donor audio, and prior effect "
              "is the change in predicted presence when altering only the earlier B reply. "
              "All values are percentages or percentage-point changes.",
              ["Model", "Reader input", "Accuracy", "Swap drop [95\\%]", "Both correct", "Prior effect [95\\%]"],
              intervention_rows, "llrrrr"),
        table("All 840 STARSS23 follow-up positions. Each cell gives accuracy (\\%), acoustic reads (\\%) "
              "and mean end-to-end latency in milliseconds. Timings use independent seed-17 sessions. "
              "The same waveform and byte ceiling apply to all arms.",
              ["Read policy", *NAMES.values()], cost_rows, "lrrr"),
        r"\paragraph{External transfer.} With prior turns retained, restating B changes accuracy by "
        + triple("full_history", "raw_history") + " points on Qwen, MiDashengLM and Voxtral respectively. "
        + "Once the current question names its event, removing the dialogue prefix changes accuracy by "
        + triple("full_only", "full_history") + " points in the same order. "
        + "The paired room intervals quantify recording variation within this conversational design. "
        + "The interventions distinguish a response to altered audio from a response to a changed prior answer.",
    ]
    (BUILD / "dialogue_controls.tex").write_text(external.pop(0))

    def evidence(arm, key):
        return ", ".join(f"{val(m, 'B', arm, key):.1f}" for m in NAMES)

    external.append(
        r"\paragraph{Audio and earlier replies.} For the resolved query with history, changing just "
        "the earlier B answer from No to Yes shifts the probability of predicting B presence by "
        + evidence("full_history", "prior_effect") + " points across the three readers. Swapping the "
        + "audio for its opposite-B partner with the wording and history held fixed changes original-label "
        + "accuracy by a drop of " + evidence("full_history", "acoustic_drop")
        + " points. With only the resolved query, the corresponding drops are "
        + evidence("full_only", "acoustic_drop") + ". A negative drop means the donor audio increases "
        + "agreement with the original label. The two interventions use different outcome scales."
    )
    strict = [summary[m, "B_same_other_classes", "full_only"] for m in NAMES]
    assert all(int(r["positions"]) == 31 * 2 * 3 for r in strict)
    external.append("Of the 60 donor pairs, 31 match on the presence of all twelve other annotated classes. "
                    "For the resolved standalone reader on these pairs, the original-label accuracy drops by "
                    + ", ".join(f"{float(r['acoustic_drop']):.1f}" for r in strict)
                    + " points for Qwen, MiDashengLM and Voxtral. This controls class co-occurrence while "
                    + "allowing intensity, source location, timing and unlabelled sounds to differ.")
    def cache_numbers(key):
        return ", ".join(f"{float(cached[m, 'B'][key]):.1f}" for m in NAMES)

    external.append(
        r"\paragraph{Caching each newly introduced topic.} In a supplementary exact replay, "
        "when the frozen tracker links to an introduction, we read the answer already present in that "
        "dialogue turn and reverse it if the question's polarity has changed. At other turns the "
        "binary-header policy uses the same standalone acoustic request or stored first answer. "
        "The reader sees no earlier answers on these acoustic calls, so its recorded responses can "
        "be reused exactly. This policy reaches "
        + cache_numbers("cache_accuracy") + r"\% on B, compared with "
        + cache_numbers("baseline_accuracy") + r"\% for the first-answer archive, in model order. "
        + "Across all readers, acoustic calls fall from every B revisit to zero. Positive restatements "
        + "had the same answer under both policies. The net benefit comes from correctly complementing an "
        + "earlier decision for an absence query. A wrong introduction can still propagate. Across all seven follow-ups "
        + r"the event cache calls the acoustic reader on 28.6\% of turns. No latency was measured for this replay."
    )
    (BUILD / "dialogue_external.tex").write_text("\n\n".join(external))
    (BUILD / "dialogue_conclusion.tex").write_text(
        r"\section{Conclusion}" + "\nA first answer leaves an editable trace in a short audio memory. "
        "Resolving a reference before replay can recover a second event in controlled dialogue. "
        "Transferring that benefit to human questions requires deciding whether a prior reply actually establishes the requested fact. "
        "In AVSD, permitting full-history text generation on skipped reads largely recovered replay's source agreement on 186 turns. "
        "Equal-budget random selection performed similarly, and two reviewers found no consistent decoder improvement on 80 separate recordings. "
        "A quotation check identified more referents on multi-topic histories, yet it also reused answers to questions that required fresh evidence and increased processing time. "
        "In spontaneous spoken clarification, the response people supplied often contained recoverable evidence that the frozen route failed to acquire. "
        "Future evaluations should vary the recording and the cited reply independently, score the intended referent and complete answer separately, and charge the cost of deciding when to listen.\n")
    env = dict(os.environ, TEXMFVAR=str(BUILD / "texmf"), TMPDIR=str(PAPER.parent / "tmp"),
               BIBINPUTS=f".:{PAPER}:", BSTINPUTS=f".:{PAPER}:")
    latex = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "-output-directory=build", "dialogue_memory.tex"]
    for i, command in enumerate((latex, ["bibtex", "build/dialogue_memory"], latex, latex)):
        with (BUILD / f"dialogue-pass-{i}.log").open("w") as output:
            subprocess.run(command, cwd=PAPER, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
    log = (BUILD / "dialogue_memory.log").read_text()
    for issue in ("There were undefined references", "There were undefined citations", "Citation \x60"):
        if issue in log:
            raise RuntimeError(issue)
    shutil.copyfile(BUILD / "dialogue_memory.pdf", PAPER / "dialogue_memory.pdf")


if __name__ == "__main__":
    BUILD.mkdir(exist_ok=True)
    with (BUILD / ".dialogue-build.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        main()


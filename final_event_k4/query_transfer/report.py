"""Build a short research note with primary contrasts, transfer controls and probe coverage."""
import json
import os
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main():
    results=json.loads((ROOT/"summary.json").read_text())
    probe=json.loads((ROOT/"readout_summary.json").read_text())
    category=json.loads((ROOT/"category_summary.json").read_text())
    def p(x):return f"{100*x:.1f}"
    def ci(x):return f"{p(x['estimate'])} [{p(x['ci95'][0])}, {p(x['ci95'][1])}]"
    doc=r"""\documentclass[10pt]{article}
\usepackage[margin=0.75in]{geometry}\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{booktabs,graphicx,hyperref}
\hypersetup{colorlinks=true,urlcolor=blue}\pagestyle{plain}\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\begin{document}
{\Large\bfseries When the question changes}\\[3pt]
{\large Testing reusable four-vector audio memories}\\
Multimodal AI final project research note \hfill December 2026
\section*{Can a memory written for one event answer a question about another?}
For each pair of events A and B we collected all four combinations of their presence. A writer hears a recording and receives the question about A. The frozen reader sees the resulting four vectors and answers either the question about A or a question about B. Both readouts use the very same representation. A and B have independently balanced binary labels. Remembering the correct answer to A alone gives no information about the correct answer to B.
\begin{center}\includegraphics[width=.94\linewidth]{query_transfer.pdf}\end{center}
Figure 1. Fraction of pairs for which both answers are correct. Each pair holds the other event's presence fixed while the target changes. Each domain contains 32 independent groups, 128 recordings and 256 pair judgments per seed across two answer layouts. Intervals resample whole groups after averaging seeds 17, 23 and 41. DESED comparisons use different source videos with potentially different backgrounds.
\begin{center}\begin{tabular}{lrr}\toprule
Paired accuracy averaged over three seeds (\%) & ESC-50 & DESED\\\midrule
"""
    for name,title in (("targeted_matched","Writer and reader ask the same question"),("targeted_paraphrase","Writer receives a paraphrase of the same question"),("targeted_redirect","Reader asks about the independent event"),("targeted_copy","Carry the writer-side matched answer over to the new question"),
                       ("blind","Audio-only writer"),("pool4","Four fixed temporal means"),("full","Full audio"),("text","Text only")):
        doc+=title+" & "+" & ".join(p(results[d]["metrics"][name]["paired"]["estimate"]) for d in ("ESC","DESED"))+r"\\"+"\n"
    doc+=r"\bottomrule\end{tabular}\end{center}"+"\n"
    doc+="When redirected, the original reader repeated its answer to the first event on "+p(results["ESC"]["metrics"]["targeted_redirect"]["agrees_with_original_prediction"]["estimate"])+r"\% of ESC trials and "+p(results["DESED"]["metrics"]["targeted_redirect"]["agrees_with_original_prediction"]["estimate"])+r"\% of DESED trials."
    doc+=r"""
\textbf{Construction.} The controlled mixtures recombine complete ESC-50 recordings. The external evaluation uses real clips with strong DESED annotations and unique source videos. The new writers saw only the original ESC fold 1 training data. We fixed the external source selection and training intervention before scoring. Both the original and follow-up writers use the same trainable query embeddings and output scale and bias. The decoder never receives raw audio in a writer condition.
\newpage
\section*{What changed when we trained for a different follow-up?}
The original writer receives the same target as the reader during training. The follow-up writer has the same initialization within seed, reader targets, option layouts, 384 updates and four losses per update. For each recording and reader event one of two training exposures instead supplies an independent event question to the writer. The table reports differences in paired accuracy in percentage points, with recording-group 95\% intervals.
\begin{center}\small\begin{tabular}{lrr}\toprule Contrast & ESC-50 & DESED\\\midrule
"""
    for key,title in (("targeted_matched minus targeted_redirect","Original writer, same minus redirected question"),
      ("targeted_matched minus blind","Original writer, same question minus audio-only"),
      ("followup_redirect minus targeted_redirect","Follow-up training effect, redirected question"),
      ("followup_matched minus targeted_matched","Follow-up training effect, same question"),
      ("followup_half_matched minus targeted_half_matched","Follow-up training effect, equal query mix")):
        doc+=title+" & "+" & ".join(ci(results[d]["contrasts"][key]["paired"]) for d in ("ESC","DESED"))+r"\\"+"\n"
    doc+=r"\bottomrule\end{tabular}\end{center}"+"\n"
    doc+="In a two-question workload, linear interpolation of the observed pair scores favors the original question-aware writer over the audio-only writer when the original target recurs more than "+p(results["ESC"]["crossover_match_fraction"])+r"\% of the time on ESC or "+p(results["DESED"]["crossover_match_fraction"])+r"\% on DESED. These are descriptive thresholds for these samples."
    doc+=r"""
\section*{Does the other sound leave evidence in the latent?}
In an exploratory readout, we estimated a difference vector for each named event on training recordings only, using pairs whose writer question and its true answer were held fixed. On held-out pairs we tested whether the direction for the subsequently queried event ranked the positive recording higher. The wrong-event control averages all other training directions. The reader-margin column ranks the same pairs using the reader's continuous yes/no preference. Each ranking compares two candidate recordings, giving a 50\% chance baseline.
\begin{center}\small\begin{tabular}{lrrrr}\toprule
Split & Pairs/seed & Event direction & Wrong direction & Reader margin\\\midrule
"""
    for d,m in probe.items():
        doc+=d+" & "+str(m["pairs_per_seed"])+" & "+" & ".join(ci(m[k]) for k in ("probe","wrong_direction","reader_margin"))+r"\\"+"\n"
    doc+=r"""\bottomrule\end{tabular}\end{center}
The held-out rankings reveal acoustic evidence about the other event that the original reader rarely used to change its binary answer. External probing is limited to cat, dog and vacuum cleaner because their stems match those in probe training. All ten DESED labels are included in the main behavioral evaluation. Macro-averaging the ten event classes gives """
    doc+=p(category["class_macro"]["targeted_matched"])+r"\% on the same question and "+p(category["class_macro"]["targeted_redirect"])+r"\% after redirection."
    doc+=r"""
\section*{Contribution and scope}
Question-aware token selection, continuous audio thinking, acoustic memory under dialogue history and query-independent reusable audio-visual memory all have precedents. This experiment measures the cost of committing a fixed-size latent to one event, distinguishes retention of an old answer from answering an independent question, and tests a controlled change to the training objective. Its direct evidence concerns one backbone and one vector budget on binary environmental sound questions. The natural recordings add background and label variation. They cannot isolate a single physical intervention on the soundscape. The probe supports statements about discriminability in a two-candidate test. Pretraining exposure is unknown, intervals condition on three seeds, and exploratory contrasts have no multiplicity adjustment.

\small Related work and data. \href{https://arxiv.org/abs/2610.26258}{AudioScorer},
\href{https://arxiv.org/abs/2606.18273}{Continuous Audio Thinking},
\href{https://swagshaw.github.io/EnvMem/}{EnvMem},
\href{https://arxiv.org/abs/2611.23085}{Transfer Once, Ask Locally},
\href{https://dcase-repo.github.io/dcase_datalist/datasets/sounds/desed2019_eval_real.html}{DESED public evaluation data}.
\end{document}"""
    tex=ROOT/"research_note.tex";tex.write_text(doc)
    temp=ROOT.parent/"tmp"/"query-transfer-tex";temp.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,TMPDIR=str(temp),TEXMFVAR=str(temp/"texmf-var"))
    subprocess.run(["pdflatex","-interaction=batchmode","-halt-on-error","-output-directory",str(temp),str(tex)],
                   env=env,cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    (ROOT/"research_note.pdf").write_bytes((temp/"research_note.pdf").read_bytes())
if __name__=="__main__":main()

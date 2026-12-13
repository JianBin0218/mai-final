"""Typeset the three-backbone comparison from audited trial summaries."""


def write_cross_model(data, dev, path):
    domains = {
        "ESC": "ESC",
        "DESED": "Domestic",
        "Urban0": "Urban 0 dB",
        "Urban6": "Urban 6 dB",
        "DogEngine": "Dog/engine",
    }
    models = ("Qwen2-Audio", "Phi-4-multimodal", "MiDashengLM-7B")
    pair, single = dev["paired"], dev["single"]
    lines = [
        r"\subsection{Does answer persistence transfer across backbones?}",
        r"Phi-4-multimodal-instruct~\cite{phi4} uses a Conformer encoder and a frozen speech-specific LoRA. MiDashengLM-7B-1021~\cite{midasheng} uses a Dasheng spectrogram encoder, five-frame subsampling and a Qwen2.5-Omni-derived text decoder. This comparison varies acoustic architecture and training recipe while the first and third models share language-model ancestry. Each seed uses the same 192 training mixtures, question schedule, 384 updates and four learned query positions. Hidden widths differ (4,096, 3,072 and 3,584 respectively).",
        r"We selected MiDashengLM using the 32 reserved ESC development triples. We prespecified a 15-point full-audio advantage on complementary pairs and positive lower 95\% group-bootstrap bounds for both paired and individual accuracy gains. "
        + rf"Full-audio and text-only paired scores were {100 * pair['full']:.1f}\% and {100 * pair['text']:.1f}\% (difference interval {100 * pair['low']:.1f} to {100 * pair['high']:.1f} pp). Individual scores were {100 * single['full']:.1f}\% and {100 * single['text']:.1f}\%. We then opened the held-out test for this backbone.",
        r"\begin{table*}[t]\centering\small",
        r"\begin{tabular}{lrrrrrrrrr}\toprule",
        r"&\multicolumn{3}{c}{Qwen2-Audio}&\multicolumn{3}{c}{Phi-4-multimodal}&\multicolumn{3}{c}{MiDashengLM-7B}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Dataset & Match & Redirect & Repeat & Match & Redirect & Repeat & Match & Redirect & Repeat\\\midrule",
    ]
    for domain, name in domains.items():
        row = [name]
        for model in models:
            w = data[domain][model]["writer"]
            row.extend(
                f"{100 * w[m]['estimate']:.1f}"
                for m in ("matched_pair", "redirect_pair", "repeat")
            )
        lines.append(" & ".join(row) + r"\\")
    lines.extend(
        [
            r"\bottomrule\end{tabular}",
            r"\caption{Matched and redirected complementary-pair accuracy, and single-answer agreement with the original prediction from the identical four-vector memory. Percentages average three fixed writer seeds on identical clips, questions and answer layouts. The two urban gain conditions share source recordings.}\label{tab:backbones}\end{table*}",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def write_readout(data, path):
    names = {
        "ESC": "ESC",
        "DESED": "Domestic",
        "Urban0": "Urban 0 dB",
        "Urban6": "Urban 6 dB",
        "DogEngine": "Dog/engine",
    }
    lines = [
        r"\begin{table*}[t]\centering\small",
        r"\begin{tabular}{lcrrrrrr}\toprule",
        r" & Eligible & \multicolumn{3}{c}{Qwen2-Audio} & \multicolumn{3}{c}{MiDashengLM-7B}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Dataset & questions & Native & Latent ridge & Pooled ridge & Native & Latent ridge & Pooled ridge\\\midrule",
    ]
    for key, name in names.items():
        d = data[key]
        row = [name, f"{d['eligible_questions']}/{d['candidate_questions']}"]
        for model in ("Qwen2-Audio", "MiDashengLM"):
            e = d[model]["estimates"]
            row.extend(f"{100*e[k][0]:.1f}" for k in ("native", "ridge", "pool"))
        lines.append(" & ".join(row) + r"\\")
    lines.extend([
        r"\bottomrule\end{tabular}",
        r"\caption{Single-recording accuracy (\%) on the independent second event, averaged over the same three writer seeds. Native and latent ridge read identical four-vector memories. Pooled ridge reads four temporal averages of each backbone's projected audio. Both ridge classifiers use only ESC training recordings and are evaluated on the same eligible follow-ups.}\label{tab:readoutmodels}\end{table*}",
    ])
    path.write_text("\n".join(lines) + "\n")

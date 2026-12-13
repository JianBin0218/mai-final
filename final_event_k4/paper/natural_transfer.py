"""Typeset the completed natural-dialogue transfer, using the paired recording archives."""
import hashlib
import json

from natural_results import MODELS


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def section(study):
    wave = study / "waveform_control"
    hit = study / "reuse_reader"
    rich = study / "human_multitopic"
    budget = read(wave / "budget_full.json")
    timing = read(wave / "paired_budget.json")
    primary = read(hit / "results.json")
    secondary = read(hit / "affected_review_results.json")
    assert timing["budget"] == digest(wave / "budget_full.json")
    assert primary["grades"] == secondary["primary"] == digest(hit / "graded.json")
    costs = read(hit / "cost.json")["models"]
    table, time_pairs, matched = [], [], []
    for model, name in MODELS:
        a = budget["groups"][model]["all"]["matched"]
        b = primary["groups"][model]["intact/reuse"]
        c = secondary["groups"][model]["intact"]
        assert a["n"] == 186 and a["reads"] == 153
        assert (b["deployed"]["n"], c["deployed"]["n"]) == (15, 15)
        assert costs[model]["intact"]["encodes"] == 65
        cells = [name, a["audio"], a["original"], a["selected"], f"{a['expected_random']:.1f}"]
        for v, f in ((b, "full"), (c, "full")):
            cells.append(f"{v['deployed'][f]}/{v['native_full'][f]}")
        table.append(" & ".join(map(str, cells)) + r"\\")
        t = timing["models"][model]
        time_pairs.append(f"{t['direct_reader_ms']:.0f} to {t['selected_reader_ms']:.0f}")
        matched.append(f"{a['random_range'][0]}--{a['random_range'][1]}")
    panel = read(rich / "results.json")
    masked = read(rich / "secondary_results.json")
    assert masked["results"] == digest(rich / "results.json")
    assert panel["forms"] == {"REUSE": 3, "DETAIL": 10, "NEW": 8}
    policy_rows = []
    for arm, label in (("listen/17", "Replay"), ("frozen/17", "First answer"), ("topic/17", "Topic cache"),
                       ("fact/17", "Evidence check"), ("certificate/17", "Checked quotations")):
        answers, reads, refs, decisions = [], [], [], []
        for model, _ in MODELS:
            g = masked["groups"][model]["all"][arm]
            cases = [r["results"][arm] for r in panel["models"][model].values()]
            answers.append(f"{g['phi_full']}/{g['full']}")
            reads.append(sum(v["reads"] for v in cases))
            refs.append(sum(v["ref_hit"] or 0 for v in cases))
            decisions.append(sum(v["decision"] for v in cases))
            if arm == "frozen/17":
                for r in panel["models"][model].values():
                    assert all(r["results"][f"frozen/{s}"]["full"] == r["results"][arm]["full"] and
                               r["results"][f"frozen/{s}"]["reads"] == r["results"][arm]["reads"] for s in (23, 41))
        assert len(set(reads)) == len(set(refs)) == len(set(decisions)) == 1
        row = [label, str(reads[0]), "--" if arm == "listen/17" else str(refs[0]), str(decisions[0]), *answers]
        policy_rows.append(" & ".join(row) + r"\\")
    repair = read(study / "turn_transcript/backbones.json")
    pcm = read(study / "spoken_reference/pcm_summary.json")
    assert repair["pcm_grade"] == pcm["grade"] == digest(study / "spoken_reference/pcm_grades.csv")
    asr = repair["groups"]["all"]
    recovered = [str(pcm["rows"][m]["all"]["actual"]["counts"]["full"]) for m, _ in MODELS]
    return "\n\n".join([
        r"\subsection{Does the route select the turns that benefit from sound?}",
        "We held the read quota fixed on 186 acoustic questions and generated two replies per recording with the same native reader, "
        "once with aligned audio and once with only the full human conversation prefix. This gives the counterfactual outcome of either choice on every question. "
        "A comparison gate assigns exactly the observed number of reads within each sampling stratum and binary/open question form. "
        "We enumerate all such assignments. The observed full-history scores fall inside the central 95\\% random-assignment ranges for all readers ("
        + ", ".join(matched) + ", in model order). "
        "The mean measured reader time in milliseconds changes from " + ", ".join(time_pairs)
        + " for direct replay versus selective reading. These component times exclude routing and writing.",
        r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{2pt}"
        r"\caption{Complete answers on human AVSD turns. On 186 discovery turns, replay reads 186 recordings. The deployed cache, full-history text decoder, "
        r"and stratified random allocation each read 153. Random gives an expected count. On the 80-recording transfer, the final columns show cached/native-full counts on the 15 "
        r"affected turns, under two model reviewers. The other 65 replies are identical across decoder choices.}\label{tab:natural-transfer}"
        r"\begin{tabular}{lrrrrrr}\toprule & \multicolumn{4}{c}{Discovery, $n=186$} & \multicolumn{2}{c}{Transfer, $n=15$}\\"
        r"Reader & Replay & Cache & Full & Random & Phi & Codex\\\midrule" + "\n" + "\n".join(table) + r"\bottomrule\end{tabular}\end{table}",
        "We froze the decoder comparison on all 80 recordings of a separate, previously established answer-support panel. "
        "Their earlier policy outcomes were known. The decoder received either the cited exchanges alone or the full history. "
        "Masking the cited witness triggered replay on all eight edited prefixes. Masking an unrelated exchange retained reuse on five of eight. "
        "On the 15 intact reuse decisions the gate examined an average of "
        + f"{costs['qwen']['intact']['on_hits']['full']['gate_turns']:.1f} prior turns and selected "
        + f"{costs['qwen']['intact']['on_hits']['cited']['decoder_turns']:.1f}. "
        "The complete-answer comparison changed direction across panels on Qwen and Voxtral. For MiDashengLM the two reviewers even disagreed on the direction of transfer. "
        + f"Their binary full-credit judgments agreed on {secondary['unique_full_agreement']}/{secondary['unique']} distinct affected packets, including masking controls. "
        "Table~\\ref{tab:natural-transfer} therefore reports both reviews. Human observer agreement can reward a plausible reply even when it came from a different recording.",
        r"\subsection{What changes when several sounds have already been discussed?}",
        "We screened the unedited prefixes and questions of 96 additional human conversations before seeing the final human reply. "
        "Twenty-one eligible recordings had three or more sound topics already under discussion. Only four prefixes affirmatively reported three or more audible sources. "
        "The prospective audit identified three equivalent requests, ten new properties of a discussed sound and eight new requests. "
        "Fifteen had a prior turn that could anchor the current question. Each row of Table~\\ref{tab:rich-transfer} uses the same recordings and supplied history.",
        r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{2pt}"
        r"\caption{Twenty-one human multi-topic follow-ups. Ref counts correct prior-turn selections on 15 anchored requests. Act counts correct reuse, replay or clarification decisions "
        r"on all 21. In the last columns each entry gives full-credit counts under Phi and a condition-masked Codex review. The first-answer results were identical on all three seeds.}"
        r"\label{tab:rich-transfer}\begin{tabular}{lrrrrrr}\toprule Policy & Reads & Ref & Act & Qwen & MiDash. & Voxtral\\\midrule"
        + "\n" + "\n".join(policy_rows) + r"\bottomrule\end{tabular}\end{table}",
        "The quotation policy asks a frozen model to cite earlier replies, checks that each quotation matches its source turn, and verifies the proposed answer before reuse. "
        "It selected the correct reference on 11/15 questions and skipped seven reads. Only two of its seven reuses settled the requested fact under the prospective labels. "
        "Three others concerned a new property and two asked for new evidence. The slightly higher answer scores therefore coexist with fewer correct evidence decisions. "
        "Its mean cost, including the singleton check and measured replay on misses, was "
        + ", ".join(f"{panel['groups'][m]['all']['certificate/17']['ms']['mean']/1000:.1f}" for m, _ in MODELS)
        + " seconds per follow-up. For direct replay the corresponding figures were "
        + ", ".join(f"{panel['groups'][m]['all']['listen/17']['ms']['mean']/1000:.2f}" for m, _ in MODELS)
        + ". Phi also produced the quotation decisions, motivating the second reviewer. "
        "On a separate 24-question challenge the same check rejected all three previously unsupported reuses but replayed every recording. "
        "It missed one ambiguous comparison set. An observer had already mentioned both a man's sneeze and another voice, so asking about any other sound could exclude either just the sneeze or both sounds.",
        r"\paragraph{Acquiring a clarifying reply.} In a separate transfer to 26 spontaneous repair requests in 16 ICSI meetings~\cite{icsimeetings}, "
        "we used annotated turn boundaries and a CPU Whisper-large-v2 transcriber to recover the actual interlocutor's reply. "
        + f"The verbatim automatic transcript resolved {asr['actual']['grades']['full']}/26 requests, versus {asr['previous']['grades']['full']}/26 with the preceding turn "
        + f"and {asr['shifted']['grades'].get('full',0)}/26 with displaced speech. "
        "The three acoustic readers given the actual response waveform recovered " + ", ".join(recovered) + " of 26. "
        "The mean time until the actual reply ended was " + f"{asr['actual']['mean_human_wait_s']:.1f} seconds. " + f"Transcribing it on CPU took {asr['actual']['mean_write_ms']/1000:.1f} seconds on average. " 
        "With automatic transcripts, the frozen route selected nine responses and resolved three requests, two of 18 references and one of eight repetitions. "
        "This comparison measures selection and interpretation of observed human responses. A partner's reply to a system-generated clarification remains unobserved.",
    ])


def decoder_controls(study):
    transfer = study / "reuse_reader"
    groups = read(transfer / "results.json")["groups"]
    controls = []
    for arm, label in (("direct", "Replay"), ("flan_cited", "Cited, FLAN (deployed)"),
                       ("flan_full", "Full, FLAN"), ("native_cited", "Cited, native"), ("native_full", "Full, native")):
        cells = [groups[m]["intact/all"][arm] for m, _ in MODELS]
        assert all(v["n"] == 80 and v["reads"] == cells[0]["reads"] for v in cells)
        controls.append(" & ".join([label, str(cells[0]["reads"]), *(str(v["full"]) for v in cells)]) + r"\\")
    rich = read(study / "human_multitopic/results.json")["models"]
    stratified = []
    for form, name in (("REUSE", "Equivalent"), ("DETAIL", "New property"), ("NEW", "New request")):
        for arm, label in (("listen/17", "Replay"), ("frozen/17", "First answer"), ("topic/17", "Topic cache"),
                           ("fact/17", "Evidence check"), ("certificate/17", "Quotations")):
            per_model = [[r["results"][arm] for r in rich[m].values() if r["form"] == form] for m, _ in MODELS]
            common = per_model[0]
            refs = [r["ref_hit"] for r in common if r["ref_hit"] is not None]
            scores = [str(sum(r["full"] for r in rows)) for rows in per_model]
            stratified.append(" & ".join([f"{name} ({len(common)})" if arm == "listen/17" else "", label,
                                            str(sum(r["reads"] for r in common)), f"{sum(refs)}/{len(refs)}" if refs else "--",
                                            str(sum(r["decision"] for r in common)), *scores]) + r"\\")
    diagnostic = study / "native_multitopic"
    phi = read(diagnostic / "independent.json")["groups"]["all"]
    codex = read(diagnostic / "results.json")["groups"]["all"]["arms"]
    arms = ("roles/aligned", "bare/aligned", "roles/donor", "bare/donor")
    counts = [f"{phi[a]['grades'].get('fully',0)}/{codex[a]['grades'].get('full',0)}" for a in arms]
    return "\n\n".join([
        r"\subsection{Decoder transfer and reference selection}",
        r"\begin{table}[t]\centering\scriptsize\caption{Complete Phi-rated answers across all 80 held-out recordings. Cited/full changes the history given to the answer generator. "
        r"FLAN/native changes the generator and its prompt. All four reuse methods have identical gate decisions and acoustic calls.}\label{tab:decoder-factor}"
        r"\begin{tabular}{lrrrr}\toprule Reader on reuse & Reads & Qwen & MiDash. & Voxtral\\\midrule"
        + "\n" + "\n".join(controls) + r"\bottomrule\end{tabular}\end{table}",
        "Table~\\ref{tab:decoder-factor} separates longer history from using the acoustic backbone as the text decoder. "
        "On the 15 actual reuse turns, switching from cited FLAN to full native produced one gain and two losses for Qwen, "
        "three gains and zero losses for MiDashengLM, and two gains and three losses for Voxtral under Phi. "
        "The 95\\% paired bootstrap intervals for the change in full-credit fraction were "
        + ", ".join("[" + ", ".join(f"{x:+.2f}" for x in groups[m]["intact/reuse"]["native_full"]["paired"]["deployed"]["interval"]) + "]" for m, _ in MODELS)
        + ". Intervals condition on these recordings. Source judgments on edited histories still refer to the original observer's reply.",
        r"\begin{table*}[t]\centering\small\caption{Multi-topic human follow-ups by prospective evidence class. Reads, correct anchored references (with denominator), and correct actions "
        r"are shared across readers. The final three columns count complete Phi-rated answers. A replay baseline does not output an antecedent.}\label{tab:rich-strata}"
        r"\begin{tabular}{llrrrrrr}\toprule Class & Policy & Reads & Reference & Action & Qwen & MiDashengLM & Voxtral\\\midrule"
        + "\n" + "\n".join(stratified) + r"\bottomrule\end{tabular}\end{table*}",
        "On the three prospectively equivalent questions, the checked quotations selected earlier evidence on two "
        "and replayed the third (Table~\\ref{tab:rich-strata}). Five skips on the other two classes illustrate why correct final answers alone can overstate correct routing. "
        "In an additional diagnostic on these same 21 questions, we preserved the native Qwen role template and crossed the entire task instruction with the recording. "
        "Complete-answer counts under Phi/Codex were " + counts[0] + " with the instruction and " + counts[1] + " without it on aligned audio. "
        "Substituting a different duration-matched recording gave " + counts[2] + " and " + counts[3]
        + ". The shared questions and unequal judge thresholds limit conclusions about an individual recording.",
    ])

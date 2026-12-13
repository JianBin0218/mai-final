"""Generate the natural follow-up audit section directly from the separately hashed blind ratings."""
import csv
import hashlib
import json
from natural_controls import annotation as annotation_controls, clarification_turn, heldout_clarification, order as order_controls, spoken as spoken_controls
from natural_results import MODELS, ARMS, acoustic_byte_section, observer_section, crossover_section, history_section, probability_section, section as result_section
from natural_transfer import decoder_controls, section as transfer_section
from pathlib import Path


def section(study):
    data=json.loads((study/"review_audit_test.json").read_text())
    assert hashlib.sha256((study/"second_test.csv").read_bytes()).hexdigest()==data["source_sha256"]
    rows=data["rows"]
    sample=json.loads((study/"sample.json").read_text())["samples"]
    keys={r["key"] for r in sample if r["split"]=="test"}
    assert len(rows)==data["n"] and all(r["key"] in keys for r in rows)
    prob=json.loads((study/"random_audit.json").read_text())["rows"]
    assert {r["key"] for r in prob}=={r["key"] for r in sample if r["split"]=="test" and r["stratum"]=="probability"}
    reference=json.loads((study/"complete_source_audit.json").read_text())["counts"]
    groups=[("probability","Random"),("qualified_sound","Sound and qualifier"),
            ("other_sound","Other repeated sound"),("implicit_next","Implicit follow-up")]
    complete=json.loads((study/"complete_audit.json").read_text())
    assert {r["key"] for r in complete["rows"]}==keys
    assert all(hashlib.sha256((study/n).read_bytes()).hexdigest()==h for n,h in complete["files"].items())
    lines=[]
    for name,label in groups:
        members=[r for r in complete["rows"] if r["stratum"]==name]
        audio=[r for r in members if r["domain"]=="AUDIO"]
        values=[len(members),len(audio)]+[sum(r["action"]==k for r in audio)
                                           for k in ("REUSE","DETAIL","NEW","UNCLEAR")]
        lines.append(label+" & "+" & ".join(map(str,values))+r" \\")
    with (study/"complete_component_contrasts.csv").open() as f:
        contrasts={(r["metric"],r["base"]):r for r in csv.DictReader(f)
                   if r["domain"]=="audio" and r["sample"]=="pooled_audited"}
    direct=contrasts["correct_decision","always_read"]
    mask=contrasts["correct_decision","unmasked"]
    false=contrasts["false_reuse","unmasked"]
    reuse=contrasts["correct_reuse","always_read"]
    read=contrasts["read","always_read"]
    def effect(r):
        return (f"{100*float(r['delta']):+.1f} points "
                f"(95\\% interval {100*float(r['lo']):+.1f} to {100*float(r['hi']):+.1f})")
    reading=(r"\paragraph{What does the sufficiency check add?} On all "
             + f"{direct['n']} reviewed acoustic targets, the full verifier requested {read['full']} reads and grounded "
             + f"{reuse['full']}/{reuse['n']} eligible reuses in all required earlier turns. "
             + f"Masking the prior answer reduced incorrect reuse from {false['baseline']} to {false['full']} on "
             + f"{false['n']} questions requiring new evidence. The paired difference in correct routing was "
             + effect(mask)+" against unmasked verification and "+effect(direct)+" against always reading. "
             + f"The full policy and retrieval alone each selected the annotated action on {direct['full']}/{direct['n']} "
             + "questions. The policy treated the absence of singing as sufficient evidence about music. "
             + "We resampled videos within each stratum. The enriched pooled set measures decision behavior before acoustic generation.")
    oracle=json.loads((study/"oracle_readout_summary.json").read_text())
    stage=oracle["stages"]
    forced=oracle["by_method"]["oracle/all"]
    readout=(r"\paragraph{Giving the reader the supporting turns.} "
             + f"The correct evidence appeared in the top two retrieved turns on {stage['rank2_covered']}/{stage['repeats']} reusable questions. "
             + f"The deployed check selected all required turns on {stage['selected']}. "
             + "We then bypassed selection and supplied the annotated earlier turns to the same frozen FLAN answer generator. "
             + f"Among {forced['binary_n']} questions with an uncomplicated reference polarity, it began with the correct polarity on {forced['literal_correct']}, "
             + f"the opposite polarity on {forced['literal_opposite']} and neither on {forced['literal_missing']}. "
             + f"A method-blind model review of {oracle['reviewed_unique']} distinct replies found fully supported answers on "
             + f"{forced['fully']}/{stage['repeats']} with annotated evidence and {oracle['by_method']['rank2/all']['fully']}/{stage['repeats']} "
             + "with both retrieved turns. Extra unsupported detail counted as partial. "
             + "In one case the cited observer explicitly reported background noise, yet the generator denied hearing any. "
             + "This post-hoc diagnostic concerns a text generator on reusable queries with human histories.")
    transfer=json.loads((study/"polar_readout/results.json").read_text())
    cells={r["method"]:r for r in transfer["summaries"] if r["cohort"]=="consistent" and r["support"]=="oracle"}
    n=cells["free"]["counts"]["n"]
    corrected=cells["corrected"]
    confirm=(r"\paragraph{Confirmation on new recordings.} Before displaying a second AVSD sample, we fixed three decoder variants and sampled "
             + f"{transfer['reviewed_prefixes']} previously unused recordings enriched for sound follow-ups. "
             + f"A model reviewer saw each prefix and question and identified {transfer['eligible']} supported binary acoustic questions, of which {n} "
             + "had clear consistent human references. A reviewer blind to method credited equivalent free replies without requiring a literal Yes or No. "
             + f"Given the annotated evidence, free decoding and a forced Yes/No decoder both scored {cells['free']['counts']['candidate']}/{n}. "
             + f"Masking the evidence reduced free decoding to {cells['masked_free']['counts']['candidate']}/{n}. "
             + f"Subtracting the masked Yes/No log odds from the observed log odds scored {corrected['counts']['candidate']}/{n} "
             + f"({effect(dict(delta=corrected['delta'],lo=corrected['lo'],hi=corrected['hi']))} against free decoding). "
             + "The correction recovered all 11 positive references but only one of nine negative references. "
             + "A shift toward Yes when evidence is present does not reliably identify its polarity.")
    repair=json.loads((study/"human_repairs/decisions.json").read_text())["counts"]
    meetings=json.loads((study/"spoken_repairs/windows.json").read_text())
    retrieval=json.loads((study/"human_repairs/ranking.json").read_text())
    repairs=(r"\paragraph{When people themselves ask for clarification.} We screened consecutive AVSD exchanges for observer requests and user corrections, then reviewed the next human reply. "
             + f"On previously unused videos, {repair['request']['n']} observer turns asked the user to clarify: "
             + f"{repair['request_referent']['n']} concerned a referent and {repair['request_meaning']['n']} concerned the intended meaning. "
             + f"Users resolved {repair['resolved_followup']['n']} in the next turn. "
             + f"The frozen evidence-check policy asked for clarification on {repair['request']['frozen']}/{repair['request']['n']} requests, "
             + f"and on {repair['unknown_evidence']['frozen']}/{repair['unknown_evidence']['n']} comparison turns where the observer could not determine an answer. "
             + f"The raw ambiguity score ranked a request above an uncertain-observation control with AUROC {retrieval['auc']:.2f} "
             + f"(95\\% interval {retrieval['lo']:.2f} to {retrieval['hi']:.2f}). "
             + "The referent requests concerned visible people or objects. The search selects explicit repairs and does not estimate their prevalence. "
             + r"In a separate transfer, we screened the ICSI recordings of naturally occurring meetings~\cite{icsimeetings}. "
             + f"On {len(meetings['cases'])} requests from {meetings['recordings']} meetings, the requested speech was present before the question "
             + "and later human replies corroborated its content. We extracted 24 seconds ending at question onset and a disjoint, equally long window from the same meeting.")
    anchor_file=study/"spoken_repairs/anchor_recovery.json"
    if anchor_file.exists():
        anchors=json.loads(anchor_file.read_text())["summary"]
        repairs+=(" We specified salient terms for each human-confirmed antecedent and tested whether transcripts retained every term. "
                  + f"The last complete human utterance retained them on {anchors['manual_last']['all_terms']}/{anchors['manual_last']['n']} requests. "
                  + f"Whisper-large-v2 on the matched window retained them on {anchors['matched']['all_terms']}/{anchors['matched']['n']}, versus "
                  + f"{anchors['shifted']['all_terms']}/{anchors['shifted']['n']} using audio from elsewhere in the same meeting. "
                  + "Term presence checks lexical retention; a reader must still select the relevant speech and answer the request.")
    main = "\n".join([
        r"\section{Does a prior reply settle a natural follow-up?}",
        r"AVSD collected English question--answer exchanges between people discussing a Charades video; the answerer could see the picture and consult a scene script~\cite{avsd}. We retain the published wording and preceding replies. The released subset contains 7,637 conversations. We split by original video before policy development, sampling one target turn per video (124 development and 432 test). The test includes 144 uniformly sampled videos with a randomly selected noninitial turn. We separately enrich for sound-related turns and implicit follow-ups. A mention of a sound can lead to a question about something visible.",
        r"\paragraph{Evidence audit.} A model reviewer reads the prefix and final question, blinded to the original final reply and all policy outputs. It marks the referent and the earlier reply that settles the question, or gives a missing fact or competing interpretation. Table~\ref{tab:scopeblind} reports all 432 targets, preserving the original sampling strata. These new judgments have model authorship. The original turns and source replies have human authorship. The counts in the enriched rows characterize the selected language and cannot estimate user incidence.",
        r"\begin{table}[t]\centering\small\caption{Model review of human follow-ups. Audio counts turns classified as acoustically answerable. The final columns distinguish supported reuse, missing detail, a new subject and unresolved reference.}\label{tab:scopeblind}",
        r"\setlength{\tabcolsep}{2pt}\begin{tabular}{lrrrrrr}\toprule Sample & $n$ & Audio & Reuse & Detail & New & Unclear\\\midrule",
        *lines, r"\bottomrule\end{tabular}\end{table}",
        r"An earlier reply denying singing leaves instrumental music possible. Conversely, an observer saying that the only audible sound is eating has already ruled out an audible television. Only 10 of 108 targets immediately following a sound-related turn in the implicit-follow-up stratum were themselves acoustic under this reading. A system that estimates demand for listening from nearby sound words would count such turns. These cases motivate retrieving the particular supporting reply and checking whether it covers the requested property.",
        r"\paragraph{Human reference consistency.} Across the held-out conversations, "
        + f"{reference['binary']} of the {reference['acoustic']} audio questions were judged binary. "
        + f"Of {reference['uncomplicated']} with a clear answer to a straightforward proposition, "
        + f"{reference['uncomplicated_no_literal']} human replies omitted an initial Yes or No. "
        + f"Conversely, {reference['literal_outside_uncomplicated']} binary questions with a literal Yes or No had qualified or uncertain reference meanings. "
        + f"Of 25 turns marked reusable from the prefix, {reference['history_agreement']['consistent']} had a consistent human target reply. "
        + "One observer described apparent laughter after denying audio, leaving audible laughter unresolved. "
        + "One observer first reported hearing nothing in reply to a speech question, then reported laughter when asked about silence. "
        + "A literal reading of the earlier reply and agreement with the final human reference are distinct outcomes. "
        + "Compound or negated questions also make polarity alone unreliable. We retain the prespecified literal endpoint and report reference-relative semantic agreement separately.",
        r"\paragraph{Policy comparison.} The replay baseline hears the whole recording for each request. Two alternatives use the frozen first-answer route or a per-topic answer cache. A fourth policy retrieves two prior question--reply pairs, checks each reply and their conjunction against the follow-up, and repeats the test with the reply masked. It can reuse a supported fact, request clarification or call the same acoustic reader. Its thresholds were selected on 56 development judgments. We distinguish earlier human replies, a shared prefix generated by direct listening and rollouts using each policy's own replies. A follow-up written for a human reply may lose its referent when the system gave a different reply.",
        reading, transfer_section(study),
    ])
    supplement = "\n\n".join([
        r"\section{Additional evidence on human dialogue and controlled follow-ups}",
        r"\subsection{Annotation and answer readout}",
        annotation_controls(study), readout, confirm, observer_section(study), result_section(study), decoder_controls(study),
        r"\subsection{Clarification and acoustic order}",
        repairs, clarification_turn(study), heldout_clarification(study, MODELS),
        spoken_controls(study, MODELS), order_controls(study, MODELS, ARMS),
        r"\subsection{Sampling, conversation history and recording controls}",
        probability_section(study), history_section(study), crossover_section(study), acoustic_byte_section(study),
    ])
    return main, supplement

"""Typeset verified end-to-end natural-utterance outcomes after all three model archives finish."""
import json

MODELS=(("qwen","Qwen2-Audio"),("dasheng","MiDashengLM"),("voxtral","Voxtral"))
ARMS=(("listen","Replay"),("frozen","First answer"),("topic","Topic cache"),("fact","Evidence check"))


def section(study):
    path=study/"paper_outcomes.json"
    if not path.exists():return ""
    data=json.loads(path.read_text())["models"]
    assert set(data)=={m for m,_ in MODELS}
    rows=[];sentences=[]
    for m,label in MODELS:
        cells={(r["history"],r["arm"],str(r["seed"]),r["sample"],r["metric"]):r for r in data[m]["rows"]}
        for arm,name in ARMS:
            seed="mean" if arm=="frozen" else "17"
            def cell(metric):return cells["human",arm,seed,"all_acoustic",metric]
            a=cell("strict_literal");sem=cell("audio_semantic");c=cell("read");t=cells["human",arm,"17","all_acoustic","ms"]
            rows.append(f"{label} & {name} & {100*a['mean']:.1f} & {100*sem['mean']:.1f} & {100*c['mean']:.1f} & {t['mean']/1000:.2f} "+r"\\")
            if arm=="fact":
                d=a["paired"]
                sentences.append(f"{label}: {100*d['delta']:+.1f} points "
                                 +f"({100*d['lo']:+.1f}, {100*d['hi']:+.1f}; {a['n']} binary, {sem['n']} semantic).")
    return "\n".join([r"\paragraph{Paired answer and cost outcomes.} "
            + "Table~\\ref{tab:naturalmain} uses the human conversation prefix. Literal accuracy requires a determinate reference, "
            + "an initial Yes or No, and independent agreement that its polarity is uncomplicated. Semantic agreement credits fully supported replies on determinate acoustic targets. "
            + "For the evidence check versus replay, paired literal differences and 95\\% within-stratum video bootstrap intervals are "
            + " ".join(sentences),
            r"\begin{table}[t]\centering\scriptsize\caption{Held-out AVSD acoustic targets, pooled across the four selected strata. "
            +r"Columns give literal and semantic agreement (\%), full acoustic reads (\%) and mean seconds per follow-up. "
            +r"First-answer accuracy and reads average three seeds within each recording. Latencies use seed 17 and include routing and response generation.}\label{tab:naturalmain}",
            r"\setlength{\tabcolsep}{2pt}\begin{tabular}{llrrrr}\toprule Model & Method & Lit. & Sem. & Read & Sec.\\\midrule",
            *rows, r"\bottomrule\end{tabular}\end{table}"])



def probability_section(study):
    """Use only complete model strata and keep the denominators distinct."""
    rows = []
    paragraphs = []
    for model, label in MODELS:
        path = study / model / "probability_outcomes.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        assert (data["recordings"], data["acoustic"], data["uncomplicated"], data["rollouts"]) == (144, 15, 13, 20)
        cells = {(r["scope"], r["history"], r["arm"], r["seed"], r["metric"]): r for r in data["rows"]}
        for arm, name in ARMS:
            seed = "mean" if arm == "frozen" else "17"
            cold = cells["all", "human", arm, "17", "ms"]
            reads = cells["all", "human", arm, seed, "read"]
            sound = cells["audio", "human", arm, seed, "read"]
            hits = cells["audio", "human", arm, seed, "source_polarity"]
            conversation = cells["all", "rollout", arm, "17", "conversation_ms"]
            rows.append(f"{label} & {name} & {reads['total']:g} & {cold['mean']:.0f} & "
                        f"{sound['total']:g} & {hits['total']:g} & {conversation['mean']/1000:.2f} " + r"\\")
            if arm == "fact":
                omitted = data["human_skips"]
                acoustic = [r for r in omitted if r["domain"] == "AUDIO"]
                supported = sum(r["required"] == "REUSE" and r["action"] == "reuse" for r in acoustic)
                paragraphs.append(
                    f"On {label}, the evidence check omitted {len(omitted)} replay calls, including {len(acoustic)} on "
                    f"acoustic questions. It reused a supported acoustic fact on {supported} of those questions. "
                    f"Its paired time difference from replay was {cold['delta']:+.0f} ms per isolated follow-up "
                    f"(95\\% video bootstrap interval {cold['lo']:+.0f} to {cold['hi']:+.0f}) and "
                    f"{conversation['delta']:+.0f} ms per complete dialogue "
                    f"({conversation['lo']:+.0f} to {conversation['hi']:+.0f}).")
    if not rows:
        return ""
    return "\n".join([
        r"\paragraph{What happens under random sampling?} Table~\ref{tab:probabilitycost} uses the prespecified uniform sample. "
        "All 144 follow-ups contribute to cold latency. Fifteen ask about sound, and thirteen have an uncomplicated binary source answer. "
        "A hit requires the model to begin its reply with the reference polarity. Each of twenty preselected dialogues also runs with "
        "the policy's own replies and retains encoded audio features between turns.",
        r"\begin{table*}[t]\centering\small\caption{Random human AVSD follow-ups. The first four outcome columns use the shared human prefix. "
        r"The final column gives total seconds per dialogue with an initially empty cache. Cost includes routing and generation on a shared GPU. "
        r"First-answer reads and hits average three seeds within video. Timings use seed 17.}\label{tab:probabilitycost}",
        r"\begin{tabular}{llrrrrr}\toprule Model & Policy & Reads /144 & ms/turn & Sound reads /15 & Polarity hits /13 & s/dialogue\\\midrule",
        *rows, r"\bottomrule\end{tabular}\end{table*}", *paragraphs,
    ])


def history_section(study):
    texts = []
    for model, name in MODELS:
        folder = study / model
        if (folder / "prefix_replay_random.json").exists():
            outcomes = json.loads((folder / "prefix_replay_random.json").read_text())["binary"]
            review = json.loads((folder / "prefix_transfer_random.json").read_text())
            n = len(review["rows"])
            usable = sum(r["context"] == "compatible" for r in review["rows"])
            support = sum(r["prior"] == "supported" for r in review["rows"])
            texts.append(f"For {name}, transcript review judged that {usable}/{n} acoustic questions in the random sample "
                         f"still requested the same fact under the model prefix. The earlier model replies settled {support}/{n}. "
                         f"With the waveform and final question fixed, direct replay matched the source polarity on "
                         f"{outcomes['human']}/{outcomes['n']} compatible binary questions after the human replies and "
                         f"{outcomes['native']}/{outcomes['n']} after the model replies "
                         f"({outcomes['lost']} lost, {outcomes['gained']} gained).")
    if not texts:
        return ""
    for model, name in MODELS:
        folder=study/model
        path=folder/"prior_claims_reusable.json"
        if not path.exists():continue
        certified=json.loads(path.read_text())
        audit=json.loads((folder/"prefix_transfer_reusable.json").read_text())["rows"]
        outcome=json.loads((folder/"prefix_policies_reusable.json").read_text())["rows"]
        votes=certified["counts"]
        supported=sum(r["prior"]=="supported" for r in audit)
        missing=sum(r["prior"]=="missing" for r in audit)
        unresolved=sum(r["prior"]=="unresolved" for r in audit)
        assert supported==sum(votes.values()) and len(audit)==25
        hits=[r for r in outcome if r["arm"]=="fact" and r["action"]=="reuse"]
        matched={r["key"]:r["verdict"] for r in certified["rows"]}
        conflicts=sum(matched.get(r["source_key"])=="conflicts" for r in hits)
        texts.append(f"In the separate case series of all 25 previously human-answerable acoustic questions, the {name} "
                     f"prefix supplied an answer in {supported}, omitted a necessary fact in {missing}, and left the request unresolved "
                     f"in {unresolved}. A second reading reconstructed the implied answer from the cited replacement turns before "
                     f"comparison with the final human reply. Of the {supported} answerable cases, {votes.get('agrees',0)} agreed "
                     f"with the observer on the requested fact and {votes.get('conflicts',0)} contradicted the observer. "
                     f"The evidence check reused {len(hits)} answers, including {conflicts} that conflicted with the source.")
    full = []
    for model, name in MODELS:
        path = study / model / "history_effect.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())["summaries"]
        for row in data:
            if (row["cohort"], row["context"], row["measure"]) == ("all_acoustic", "compatible", "semantic"):
                full.append(f"{name} {row['human']}/{row['n']} after human versus {row['native']}/{row['n']} after model replies "
                            f"({row['lost']} lost, {row['gained']} gained)")
    if full:
        texts.append("Across the four strata, for compatible questions with determinate references, fully supported direct-replay "
                     "replies were as follows. " + ". ".join(full) + ". These compatibility and semantic judgments use the independent automated grader.")
    return (r"\paragraph{Does the same follow-up survive a change in the earlier replies?} "
            + " ".join(texts) + " This exploratory review used both sets of earlier replies and the original final question, with the "
            "target reply and policy decisions withheld. It has model authorship. These measurements use fixed human follow-ups.")


def crossover_section(study):
    d=study/"natural_crossover"
    path=d/"signal.json"
    if not path.exists():
        return ""
    pairs=json.loads(path.read_text())["pairs"]
    counts={k:sum(p["kind"]==k for p in pairs) for k in ("sound","music","speech")}
    general=[p for p in pairs if p["kind"]=="sound"]
    silent=sum(p["negative"]["exact_zero"] for p in general)
    higher=sum(p["positive_higher_rms"] for p in general)
    paragraph=(r"\paragraph{Identical questions across recordings.} "
               + f"On {2*len(pairs)} additional AVSD recordings, two independent dialogues ask a verbatim identical question "
               + f"with opposite reported answers. The {len(pairs)} pairs concern any audible sound ({counts['sound']}), music "
               + f"({counts['music']}) or speech ({counts['speech']}). We hold the words fixed while crossing the two previous human "
               + "conversations with the two real waveforms. A fifth input plays each recording without previous replies. "
               + f"For the general audibility questions, {silent}/{len(general)} recordings described as inaudible contained only zero "
               + f"samples. The 95th-percentile level across 100-ms frames was higher in the positive recording in {higher}/{len(general)} pairs. "
               + "The original human reports define the comparison. Waveform level alone cannot adjudicate music or speech.")
    histories=d/"history_audit.json"
    if histories.exists():
        earlier=json.loads(histories.read_text())["rows"]
        ids={p["id"] for p in pairs}
        earlier=[r for r in earlier if r["pair"] in ids]
        known=sum(r["support"] in ("yes","no") for r in earlier)
        paragraph+=(f" A separate transcript review withheld the final reply and found sufficient evidence in {known}/{len(earlier)} "
                    "original histories. The crossed histories therefore test the effect of conversational context even when it does not answer the question.")
    tags=d/"acoustic_check.json"
    if tags.exists():
        scored=json.loads(tags.read_text())["pairs"]
        assert {p["id"] for p in scored}=={p["id"] for p in pairs}
        concordance=[]
        for kind in ("speech","music","sound"):
            group=[r for r in scored if r["kind"]==kind]
            concordance.append(f"{sum(r['concordant'] for r in group)}/{len(group)} {kind} pairs")
        paragraph += (" An independent AudioSet classifier~" + r"\cite{gong2021ast}" +
                      " given only the waveforms ranked the positive-source recording higher in "
                      + ", ".join(concordance) + ". We retain every pair when scoring the dialogue policies.")
    report=d/"report.json"
    if not report.exists():
        return paragraph
    data=json.loads(report.read_text())["rows"]
    rows=[]
    for model,name in MODELS:
        def extract(arm,history,seed):
            return next(r["metrics"] for r in data if r["model"]==model and r["scope"]=="all" and
                        (r["arm"],r["history"],r["seed"])==(arm,history,seed))
        for arm,policy in ARMS:
            v=extract(arm,"both","mean" if arm=="frozen" else 17)
            numbers=" & ".join(f"{100*v[k]['mean']:.1f}" for k in ("audio_positive_change","prefix_positive_change","both_correct","read"))
            rows.append(f"{name} & {policy} & {numbers} "+r"\\")
        v=extract("listen","empty",17)
        rows.append(f"{name} & Replay, no prefix & {100*v['audio_positive_change']['mean']:.1f} & --- & "
                    +f"{100*v['both_correct']['mean']:.1f} & {100*v['read']['mean']:.1f} "+r"\\")
    return "\n".join([paragraph,r"\begin{table*}[t]\centering\small\caption{Natural verbatim-question crossover. "
                      r"Audio and prefix effects measure the change in Yes rate (points) when replacing the negative source with the "
                      r"positive one while fixing the other input. Both correct requires opposite correct replies on the two recordings "
                      r"under the same history. Reads count full-waveform access.}\label{tab:naturalcross}",
                      r"\begin{tabular}{llrrrr}\toprule Model & Policy & Audio effect & Prefix effect & Both correct (\%) & Reads (\%)\\\midrule",
                      *rows,r"\bottomrule\end{tabular}\end{table*}"])


def acoustic_byte_section(study):
    d=study/"acoustic_memory"
    if not (d/"references.json").exists():return ""
    sample=json.loads((d/"sample.json").read_text())["cases"]
    refs=json.loads((d/"references.json").read_text())["rows"]
    assert {r["key"] for r in sample}=={r["key"] for r in refs}
    positives=sum(r["meaning"]=="yes" for r in refs)
    negatives=sum(r["meaning"]=="no" for r in refs)
    text=(r"\paragraph{Writing acoustic evidence before hearing the question.} "
          + "We store one unsigned byte for each of three whole-clip acoustic measurements covering speech, music, and the complement of silence. "
          + "Each stores the largest window score, quantized to 256 levels. We freeze two thresholds per measurement on the 40-recording crossover panel. "
          + "An unqualified question about a supported property reads the corresponding byte and answers at either confidence extreme. "
          + "Other questions and intermediate scores trigger replay. A secondary composition sends these cases through the frozen evidence check. A control substitutes three bytes from a different recording in the same sampling cell. "
          + f"We selected {len(sample)} additional recordings without consulting the final human replies. Half of the questions match the frozen parser, "
          + f"and half have related wording outside its scope. A subsequent source review identified {positives} clear positive and {negatives} clear negative answers.")
    path=d/"header_outcomes.json"
    if path.exists():
        obj=json.loads(path.read_text())
        a=next(r for r in obj["summaries"] if (r["group"],r["kind"],r["method"])==("all","all","aligned"))
        b=next(r for r in obj["summaries"] if (r["group"],r["kind"],r["method"])==("all","all","permuted"))
        text+=(f" The aligned header handled {a['hits']}/{a['n']} follow-ups and agreed with the human reference on {a['correct']}/{a['determinate_hits']} "
               f"determinate hits. On these same hits, always answering No agrees on {a['no_reference']}/{a['determinate_hits']}. "
               f"The permuted control agreed on {b['correct']}/{b['determinate_hits']} determinate hits of its own. "
               f"Writing the header took {obj['mean_write_ms']/1000:.2f} seconds per recording on CPU.")
    if (d/"precision_audit.json").exists():
        audit=json.loads((d/"precision_audit.json").read_text())
        text+=(f" For {audit['errors_invariant']}/{audit['errors']} reference disagreements on cache hits, every possible "
               "unquantized score in the stored byte's bin gives the same answer under the corresponding full-precision development rule. "
               "The confirmation includes no determinate positive speech references.")
    if (d/"results.json").exists():
        results=json.loads((d/"results.json").read_text())
        for m,name in MODELS:
            s={r["measure"]:r for r in results["rows"] if (r["model"],r["arm"],r["baseline"],r["scope"])==(m,"aligned","listen","all")}
            text+=(f" Against direct replay on {name}, the change in source-polarity agreement was {100*s['correct']['delta']:+.1f} points "
                   f"(paired 95\\% interval {100*s['correct']['lo']:+.1f} to {100*s['correct']['hi']:+.1f}) and the mean read time "
                   f"changed by {s['ms']['delta']:+.0f} ms.")
            amort=next(r for r in results["break_even"] if r["model"]==m)["requests_at_observed_mix"]
            if amort is None:
                text+=" At the observed query mix, mean read savings did not offset the added CPU write."
            else:
                text+=f" At the observed query mix, offsetting the mean CPU write would require about {amort:.1f} such requests per recording."
            hybrid=next(r for r in results["rows"] if (r["model"],r["arm"],r["baseline"],r["scope"],r["measure"])==
                        (m,"hybrid","fact","all","correct"))
            text+=f" Adding the bytes before the evidence check changed agreement by {100*hybrid['delta']:+.1f} points."
    return text


def observer_section(study):
    results=[]
    for model,name in MODELS:
        path=study/model/"human_observer_endpoints.json"
        if not path.exists():continue
        data=json.loads(path.read_text())["rows"]
        rows={(r["arm"],r["metric"]):r for r in data if r["scope"]=="acoustic" and r["seed"]=="17"}
        good=rows["fact","supported_skip"];bad=rows["fact","unsupported_skip"]
        direct=rows["listen","polarity"];fact=rows["fact","polarity"]
        total=rows["fact","read"]; time=rows["fact","ms"]
        results.append(f"With {name}, the evidence check reused {good['total']:g}/{good['n']} sufficient human histories "
                       f"and {bad['total']:g}/{bad['n']} histories missing the requested acoustic fact. It called the acoustic reader "
                       f"on {total['total']:g}/{total['n']} turns. Its opening polarity agreed with {fact['total']:g}/{fact['n']} clear "
                       f"source answers, compared with {direct['total']:g}/{direct['n']} for replay. Mean time changed by "
                       f"{time['delta']:+.0f} ms per acoustic follow-up (paired 95\\% interval {time['lo']:+.0f} to {time['hi']:+.0f}).")
        gate=study/model/"shared_gate.json"
        if gate.exists():
            audit=json.loads(gate.read_text())
            hit=next(v for v in audit["human_polarity"] if v["reused"])
            transitions={(v["human"],v["native"]):v["n"] for v in audit["acoustic_transitions"]}
            results.append(f"Among the {hit['n']} reused turns with clear source polarity, the cached response agreed on "
                           f"{hit['cached_policy']} and the same reader given the waveform agreed on {hit['listen']}. When earlier "
                           f"human replies were replaced by {name}'s own replies, {transitions.get(('reuse','read'),0)} acoustic questions "
                           f"changed from reuse to replay and {transitions.get(('read','reuse'),0)} changed in the other direction.")
        check=study/model/"changed_reply_semantics.json"
        if check.exists():
            z=json.loads(check.read_text());vv=z["cases"]
            missing=sum(r["full_credit_change"]==-1 and r["route"] in ("NEW","DETAIL") for r in vv)
            supported=sum(r["full_credit_change"]==-1 and r["route"]=="REUSE" and r["cited_required"] for r in vv)
            results.append(f"On {name}, {z['n']-z['changed']}/{z['n']} reply pairs were textually identical after "
                           f"case and whitespace normalization. A model reviewer graded all {z['unique_requests']} distinct replies in the remaining "
                           f"{z['changed']} pairs, with policy labels withheld. Relative to replay, the evidence check lost full reference support on "
                           f"{z['lost']} turns and gained it on {z['gained']} ({100*z['delta']:+.1f} points, paired 95\\% interval "
                           f"{100*z['lo']:+.1f} to {100*z['hi']:+.1f}). Of the losses, {missing} needed fresh evidence and {supported} cited the "
                           "required earlier evidence. This targeted review followed inspection of the aggregate literal results and five binary errors.")

    if not results:return ""
    shared=study/"cross_reader_gate.json"
    if shared.exists():
        ss=[r for r in json.loads(shared.read_text())["rows"] if r["history"]=="human"]
        if all(r["identical_action_citations"]==r["n"] and r["identical_reused_replies"]==r["joint_reuse"] for r in ss):
            results.append("With identical human prefixes, all three runs returned the same gate actions, cited rows and cached answers. "
                           "Their paired accuracy differences against replay therefore depend on each acoustic reader's answers on the skipped turns.")
    return (r"\paragraph{Prior evidence and source agreement across acoustic questions.} "
            + "The same frozen text retriever and answer generator are shared by the three acoustic readers. "
            + "Tests on identical human prefixes vary the acoustic reader. Model-generated prefixes also vary the evidence available to the text gate. "
            + " ".join(results))

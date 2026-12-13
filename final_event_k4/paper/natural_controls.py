"""Render completed speech-repair and event-order controls with the relevant unit of analysis."""
import csv
import json


def spoken(study,models):
    d=study/"spoken_repairs";p=d/"report.json"
    if not p.exists():return ""
    results=json.loads(p.read_text())["summaries"]
    cells={(r["model"],r["arm"]):r for r in results}
    names=(("request","Request alone"),("last_transcript","Last utterance"),("full_transcript","Full manual transcript"),
           ("asr_matched","Matched ASR"),("asr_shifted","Shifted ASR"),("matched","Matched PCM"),("shifted","Shifted PCM"))
    rows=[];contrasts=[]
    for arm,label in names:
        values=[]
        for model,_ in models:
            r=cells[model,arm]
            assert sum(r["grades"].values())==11
            values.append(f"{r['grades'].get('supported',0)}/11")
        rows.append(" & ".join([label,*values])+r" \\")
    for model,name in models:
        r=cells[model,"shifted"]["paired_against_matched"]["fully_supported"]
        contrasts.append(f"{name} {100*-r['delta']:+.1f} points ({100*-r['hi']:+.1f} to {100*-r['lo']:+.1f})")
    return "\n".join([r"\paragraph{Answering human requests for repetition.} Table~\ref{tab:humanrepair} reports whether the response "
                      "recovered the requested content, graded with model and condition withheld. Matched versus shifted acoustic effects with "
                      "95\\% meeting bootstrap intervals were "+". ".join(contrasts)+".",
                      r"\begin{table}[t]\centering\scriptsize\caption{Fully supported responses to 11 human requests in 10 ICSI meetings. "
                      r"The shifted window comes from elsewhere in the same meeting.}\label{tab:humanrepair}",
                      r"\begin{tabular}{lrrr}\toprule Evidence & Qwen & MiDasheng & Voxtral\\\midrule",*rows,r"\bottomrule\end{tabular}\end{table}"])


def order(study,models,arms):
    d=study/"order_control";p=d/"paired_summary.csv"
    if not (d/"language.json").exists():return ""
    lang=json.loads((d/"language.json").read_text())
    cases=lang["cases"]
    branches=("equivalent","order","ambiguous")
    counts=[sum(k in c["questions"] for c in cases) for k in branches]
    distinct=[len({c["questions"][k]["text"].strip().casefold() for c in cases if k in c["questions"]}) for k in branches]
    intro=(r"\paragraph{Changing event order at a fixed dialogue prefix.} "
           f"An independent model author supplied two drafts for each of {len(cases)} three-sound conversations. "
           f"Review blind to onset labels retained {counts[0]} presence, {counts[1]} first-onset and {counts[2]} "
           f"ambiguous questions ({distinct[0]}, {distinct[1]} and {distinct[2]} distinct question strings, respectively). "
           "Each retained follow-up and its preceding dialogue are identical across two clips with opposite onset order.")
    if counts[2]==1:
        intro+=" The one ambiguous follow-up supports case analysis only. Generic questions asking whether either sound preceded the other did not qualify because reversing the two leaves that question's answer unchanged."
    wording=d/"wording_sensitivity.json"
    if wording.exists():
        totals=json.loads(wording.read_text())["totals"]
        intro+=(f" Of {counts[1]} ordering questions, {totals['onset_word']} explicitly mention a start or first occurrence. "
                f"Both clip labels survive an alternative reading of any occurrence beginning before another on "
                f"{totals['onset_robust']} pairs, and any active frame preceding another on {totals['frame_robust']} pairs.")
    if not p.exists():return intro
    with p.open() as f:
        cells={(r["model"],r["branch"],r["arm"],r["seed"],r["metric"]):r for r in csv.DictReader(f)}
    with (d/"blind_replies.jsonl").open() as f:
        packets={json.loads(s)["id"] for s in f}
    reviews=set()
    if (d/"reply_review.csv").exists():
        with (d/"reply_review.csv").open() as f:
            reviews={r["id"] for r in csv.DictReader(f)}
    complete=bool(packets) and packets==reviews
    rows=[];ns={}
    for model,name in models:
        for arm,label in arms:
            seed="mean" if arm=="frozen" else "17"
            def rate(branch,metric):
                row=cells.get((model,branch,arm,seed,metric))
                if row is None:return "---"
                ns.setdefault(branch,int(row["n_pairs"]))
                return f"{100*float(row['mean']):.1f}"
            vals=[rate("equivalent","both_correct"),rate("order","both_correct"),rate("order","read"),
                  rate("ambiguous","asks_for_referent") if complete else "---"]
            rows.append(" & ".join([name,label,*vals])+r" \\")
    return "\n".join([intro,
                      r"\begin{table*}[t]\centering\small\caption{Paired onset reversals. Both correct requires the appropriate literal answer on both recordings. "
                      r"The last column measures responses that ask which referent the user intended, when blind response review is complete. "
                      r"All entries are percentages.}\label{tab:onsetpair}",
                      r"\begin{tabular}{llrrrr}\toprule Model & Policy & Both correct, presence & Both correct, order & Read, order & Clarifies ambiguity \\\midrule",
                      *rows,r"\bottomrule\end{tabular}\end{table*}"])


def annotation(study):
    original=json.loads((study/"incidence_first_rater.json").read_text())["endpoints"]["independent_model_review"]
    a=original["audio_reuse"];given=original["reuse_given_audio"]
    t=(f"Under the first review, {a['n']}/{a['assessed']} randomly sampled turns were both acoustic and reusable "
       f"(95\\% Wilson interval {100*a['wilson95'][0]:.1f} to {100*a['wilson95'][1]:.1f}\\%). Among turns classified "
       f"as acoustic, the interval for {given['n']}/{given['assessed']} was {100*given['wilson95'][0]:.1f} "
       f"to {100*given['wilson95'][1]:.1f}\\%. These intervals quantify sampling variation conditional on the reviewer's labels.")
    for split,scope,name in (("dev","fixed_blind_audit/all","development audit"),
                             ("test","complete_blind_review/audio_by_independent_reviewer","held-out questions classified as acoustic by the first reviewer")):
        p=study/f"reliability_structured_{split}.json"
        if not p.exists():continue
        data=json.loads(p.read_text())
        valid=data["stats"][scope+"/strict_certificate"]["reuse"]
        raw=data["stats"][scope+"/declared_label"]["reuse"]
        cells=raw["confusion"];pos=sum(n for k,n in cells.items() if k.startswith("True/"))
        both=cells.get("True/True",0)
        t+=(f" On the {name}, the independent Phi reviewer produced usable certificates for {valid['n']}/{valid['eligible']} "
            f"cases. Its pre-validation reuse choices agreed with the first reviewer on {raw['agreed']}/{raw['n']} cases, "
            f"including {both}/{pos} of the first reviewer's positives.")
    p=study/"incidence_all_raters.json"
    if p.exists():
        obs=json.loads(p.read_text())["endpoints"]["validated_certificates"]
        q=obs["reuse_given_audio"];u=obs["audio"]
        t+=(f" On the probability sample the second reviewer validated {u['assessed']}/144 turns, classifying "
            f"{q['n']}/{q['assessed']} of its acoustic turns as reusable.")
    return t


def clarification_turn(study):
    d=study/"spoken_reference"
    required=("results.json","open_summary.json","quote_summary.json","turn_route.json")
    if not all((d/name).exists() for name in required):return ""
    binary,opened,quotes,routes=[json.loads((d/name).read_text()) for name in required]
    b=binary["summary"]
    n=b["prefix"]["n"]
    count=lambda k:b[k]["correct"]
    out=(r"\paragraph{What an interlocutor's clarification adds.} "
         f"We searched the 65 ICSI meetings outside our repetition case series. Of 30 targeted question matches, "
         f"{binary['queried']} proposed a testable interpretation of a speaker's meaning, scope or referent. "
         f"After inspecting subsequent human replies, {binary['yes']} interpretations were supported and {binary['no']} contradicted. "
         f"A fixed FLAN text reader agreed with these labels on {count('prefix')}/{n} from the prefix alone, "
         f"{count('first_reply')}/{n} with the first responding speaker's turn, {count('actual')}/{n} with the full continuation, "
         f"and {count('shifted')}/{n} with unrelated speech from the same meeting. Always accepting the proposed interpretation "
         f"scored {binary['yes']}/{n}. On the {binary['queried']-n} indeterminate cases, the reader abstained "
         f"{b['actual']['abstain_uncertain']} times even with the full continuation.")
    identity=quotes["rows"]["identity"];repeat=quotes["rows"]["repetition"]
    n_open=opened["n"];g=opened["counts"]
    out+=(f" Eight additional questions used open referential wording; four had an independently identifiable target in a different "
          f"speaker's subsequent words. For these, FLAN identified the target on {g['first_reply']['full']}/{n_open} after "
          f"receiving the first responding turn. Returning the same turn verbatim scored {identity['actual']['grades']['full']}/{n_open}; "
          f"the preceding turn and the displaced turn each scored 0/{n_open}. On 11 requests to repeat speech in ten other meetings, "
          f"the preceding turn itself supplied the requested words in {repeat['previous']['grades']['full']}/11, the responding turn "
          f"in {repeat['actual']['grades']['full']}/11, and the displaced turn in 0/11. Asking recovered "
          f"{repeat['versus_previous']['gained']} cases and lost {repeat['versus_previous']['lost']} on these paired requests. "
          f"The median wait to the end of the responding turn was {identity['actual']['median_wait']:.1f} s for references and "
          f"{repeat['actual']['median_wait']:.1f} s for repetitions. These are observed conversational delays, measured from question end.")
    r=routes["counts"]
    def cell(kind,method):
        x=r[kind][method]
        return f"{x['correct']}/{x['n']} correct with {x['requests']} subsequent turns"
    out+=(f" An exploratory FLAN intent comparison chose between quoting previous speech and waiting for the participant's reply: "
          f"{cell('identity','learned')} on references and {cell('repetition','learned')} on repetitions. "
          f"A rule using the word \\emph{{which}} scored {cell('identity','surface')} and {cell('repetition','surface')}, respectively. "
          "These selected cohorts overlap the surface rule by construction. Each condition assumes access to verbatim transcripts. "
          "Subsequent speech was observed only for the original human question; the repetition series required corroboration in the later conversation.")
    return out


def heldout_clarification(study,models):
    d=study/"spoken_reference"
    file=d/"transfer_summary.json"
    if not file.exists():return ""
    stats=json.loads(file.read_text())["summary"]
    test=json.loads((d/"transfer_sample.json").read_text())
    rows=[]
    for name,label in (("previous","Previous turn"),("actual","Responding turn"),("shifted","Displaced turn"),
                       ("surface",r"Word \emph{which}"),("learned","Frozen intent comparison"),("oracle","Oracle choice")):
        cells=[stats[t][name] for t in ("reference","repetition")]
        rows.append(" & ".join([label,*[f"{r['correct']}/{r['n']}" for r in cells],
                                str(sum(r["requests"] for r in cells))])+r" \\")
    n=sum(stats[t]["previous"]["n"] for t in ("reference","repetition"))
    x=stats["all"]["learned"];y=x["paired"]["actual"];z=x["paired"]["previous"]
    text=(r"\paragraph{Testing the frozen choice on new meetings.} "
          f"We excluded all {len(test['excluded'])} meetings represented in either earlier screen, including rejected cases. "
          f"Across the remaining 22 meetings we screened {len(test['rows'])} natural questions, including short echoes and "
          f"questions without the word \\emph{{which}}. Subsequent exchanges gave a verifiable target for {n} questions "
          f"in {x['meetings']} meetings. The model reviewer wrote targets from the original exchanges and then scored the "
          f"method-masked replies against those targets. The frozen intent comparison gained {z['gains']} and lost {z['losses']} fully "
          f"identifying replies versus always returning previous speech. Relative to always taking the responding turn "
          f"it gained {y['gains']} and lost {y['losses']}; the paired difference was {100*y['delta']:+.1f} points "
          f"(95\\% meeting bootstrap interval {100*y['ci'][0]:+.1f} to {100*y['ci'][1]:+.1f}). "
          "The cost column counts occasions requiring subsequent speech. This comparison conditions on an observed target "
          "and actual subsequent speech in the selected meetings.")
    text+=(f" Averaged over all {n} questions, the intent comparison waited {x['mean_wait']:.2f} s "
           f"for later speech versus {stats['all']['actual']['mean_wait']:.2f} s when always waiting. "
           "In one meeting the listener explicitly contrasted Transcriber with X\\_Waves, and the next speaker named Transcriber.")
    budget=d/"budget_control.json"
    if budget.exists():
        audit=json.loads(budget.read_text())["text"]
        text+=(f" Keeping the same request quotas within reference and repetition questions gives "
               f"{audit['number_of_allocations']:,} possible allocations. Uniform choice averages "
               f"{audit['mean_random']:.2f} complete answers, compared with the router's {audit['observed']} "
               f"and an attainable maximum of {audit['attainable_max']}.")
    cost=d/"route_cost.json"
    if cost.exists():
        measured=json.loads(cost.read_text())
        text+=(f" On two CPU threads, computing the intent decision took a median of {measured['median_ms']:.0f} ms per request "
               "with the text reader already loaded.")
    sections=[text,r"\begin{table}[t]\centering\small\caption{Transfer to spontaneous clarification questions. "
              r"Entries are fully identifying quotes; the oracle uses both scored responses.}\label{tab:heldoutclarify}",
              r"\begin{tabular}{lrrr}\toprule Policy & Reference & Repeat & Requests \\\midrule",*rows,
              r"\bottomrule\end{tabular}\end{table}"]
    file=d/"pcm_summary.json"
    if file.exists():
        results=json.loads(file.read_text())["rows"]
        values=[]
        for m,pretty in models:
            for name,label in (("prefix","Transcript"),("previous","Prior audio"),("actual","Response audio"),("shifted","Displaced audio"),
                               ("surface","Surface rule"),("learned","Intent comparison")):
                subset=results[m]
                accuracy=[str(subset[s][name]["counts"].get("full",0))+"/"+str(subset[s][name]["n"])
                          for s in ("reference","repetition")]
                all_=subset["all"][name]
                values.append(" & ".join([pretty,label,*accuracy,str(all_["counts"]["requests"]),f"{all_['mean_reader_ms']:.0f}"])+r" \\")
        sections.extend([r"\begin{table*}[t]\centering\small\caption{Audio readers on the held-out spontaneous clarification requests. "
                         r"All receive the same earlier transcript; choices select the actual reader outputs for the corresponding speech. "
                         r"Reader time excludes waiting for another speaker and the text routing step.}\label{tab:clarifyreaders}",
                         r"\begin{tabular}{llrrrr}\toprule Reader & Evidence & Reference & Repeat & Requests & Reader ms \\\midrule",
                         *values,r"\bottomrule\end{tabular}\end{table*}"])
    return "\n".join(sections)

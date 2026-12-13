"""Compare routing and original-query replay under the same two recorded histories."""
from collections import Counter, defaultdict
import csv
import json
from statistics import mean
import sys

from report import HERE, MODELS, OUT, collect, digest, metrics, read, write_fixed
from component_contrasts import ci


def alternatives(packets):
    extra = defaultdict(list)
    for path, multi in ((OUT/"prefix_alternative_evidence.csv", False), (HERE/"alternative_proofs.csv", True)):
        with path.open() as stream:
            for a in csv.DictReader(stream):
                if a["id"] not in packets:
                    continue
                turns = [int(j) for j in a["rows"].split("+")]
                actual = packets[a["id"]]["actual"]
                replies = json.loads(a["replies"]) if multi else [a["reply"]]
                assert len(turns) == len(set(turns)) and all(1 <= j <= len(actual) for j in turns)
                assert [actual[j-1][1] for j in turns] == replies
                extra[a["id"]].append(set(turns))
    return extra


def estimate(rows, key):
    group = defaultdict(list)
    for row in rows:
        group[row["stratum"]].append(row[key])
    bounds = ci(group)
    return dict(n=len(rows), total=sum(r[key] for r in rows), mean=mean(r[key] for r in rows),
                paired_interval=list(map(float,bounds)))


def compare(model):
    seal, packets, cases = collect([model], complete=True)
    report_path = HERE/(model+"_report.json")
    reviewed = read(report_path)
    assert reviewed["archive"] == digest(HERE/(model+".json"))
    assert all(cases[model,k] == reviewed["cases"][k] for k in seal["keys"])
    reviews = reviewed["labels"]
    extra = alternatives(packets["context"])
    linked = {}
    for key in seal["keys"]:
        case = cases[model,key]
        pair = dict(stratum=case["stratum"])
        for cond, trace in case["arms"].items():
            fact = metrics(trace, "fact/17", reviews, extra)
            replay = metrics(trace, "listen/17", reviews, extra)
            assert replay["reads"] == 1
            f = trace["finals"]["fact/17"]
            grade = reviews["answer"][f["answer"]]["grade"]
            detail = reviews["detail"][f["detail"]]["grade"] if f["detail"] else None
            if f["action"]=="read":
                # When the evidence policy chooses acoustic replay it passes the original question unchanged.
                # Preserve any actual inference discrepancy on identical inputs.
                same_read = f["answer"] == trace["finals"]["listen/17"]["answer"]
            else:
                same_read = None
            verified = bool(fact["cited_reuse"] and fact["compatible"] and grade=="agrees")
            pair[cond] = dict(action=f["action"], cited=bool(fact["cited_reuse"]), context_compatible=bool(fact["compatible"]),
                              supported=bool(fact["supported"]), answer_grade=grade, detail_grade=detail,
                              agrees=fact["observer_agreement"], replay_agrees=replay["observer_agreement"],
                              supported_agrees=int(verified), corroborated_agrees=int(verified and detail=="corroborated"),
                              read=fact["reads"], prior_ms=fact["prior_ms"], final_ms=fact["final_ms"],
                              session_ms=fact["session_ms"], replay_session_ms=replay["session_ms"],
                              prior_bytes=fact["prior_bytes"], prior_tokens=fact["prior_tokens"], same_read=same_read)
        b,d=pair["brief"],pair["detail"]
        for name in ("agrees","replay_agrees","supported_agrees","corroborated_agrees","read","prior_ms","final_ms",
                     "session_ms","prior_bytes","prior_tokens"):
            pair["change_"+name]=d[name]-b[name]
        pair["agreement_interaction"]=(d["agrees"]-d["replay_agrees"])-(b["agrees"]-b["replay_agrees"])
        pair["session_ms_interaction"]=(d["session_ms"]-d["replay_session_ms"])-(b["session_ms"]-b["replay_session_ms"])
        linked[key]=pair
    cohorts={}
    for cohort,keys in seal["cohorts"].items():
        rows=[linked[k] for k in keys];conditions={}
        for cond in ("brief","detail"):
            selected=[r[cond] for r in rows]
            assert sum(v["read"] for v in selected)==reviewed["groups"][cohort]["fact/17"]["reads"]["totals"][cond]
            cells=Counter((v["detail_grade"] or "absent", v["answer_grade"]) for v in selected if v["cited"])
            conditions[cond]=dict(supported_agrees=sum(v["supported_agrees"] for v in selected),
                    corroborated_agrees=sum(v["corroborated_agrees"] for v in selected),
                    route_vs_replay_wins=sum(v["agrees"]>v["replay_agrees"] for v in selected),
                    route_vs_replay_losses=sum(v["agrees"]<v["replay_agrees"] for v in selected),
                    same_input_differences=sum(v["same_read"] is False for v in selected),
                    cited_grade_pairs=[dict(detail=x,answer=y,n=n) for (x,y),n in sorted(cells.items())])
        transitions=[]
        for a,b in sorted({(r["brief"]["action"],r["detail"]["action"]) for r in rows}):
            subset=[r for r in rows if (r["brief"]["action"],r["detail"]["action"])==(a,b)]
            transitions.append(dict(brief=a,detail=b,n=len(subset),gained=sum(r["change_agrees"]==1 for r in subset),
                                    lost=sum(r["change_agrees"]==-1 for r in subset),matched_proof=sum(r["detail"]["cited"] for r in subset)))
        cohorts[cohort]=dict(conditions=conditions,transitions=transitions,
                             estimates={k:estimate(rows,k) for k in rows[0] if k.startswith("change_") or k.endswith("_interaction")})
    write_fixed(HERE/(model+"_paired.json"),dict(model=model,reviewed_sha=digest(report_path),rows=linked,cohorts=cohorts,
            note="Exploratory paired final-turn contrasts. Supported and agrees requires compatible context, a selected sufficient proof, and agreement with the original observer on the requested property. Specific-detail corroboration is an additional endpoint. Interaction subtracts the same prompt change under direct replay. Changes in milliseconds are measured in the shared-card environment."))
    for c,v in cohorts.items():
        print(c,v["conditions"],v["transitions"],v["estimates"]["agreement_interaction"])


if __name__=="__main__":
    assert sys.argv[1] in MODELS
    compare(sys.argv[1])

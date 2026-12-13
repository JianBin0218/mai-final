"""Compare the same follow-up under several earlier-answer writers, retaining recording as unit."""
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean
import sys

from report import HERE, MODELS, ci, digest, read, write_fixed


def interval(scores, rows):
    strata = defaultdict(list)
    for k,value in scores.items():
        strata[rows[k]["stratum"]].append(value)
    return dict(n=len(scores), total=sum(scores.values()), mean=mean(scores.values()),
                bounds=list(map(float,ci(strata))))


def summarize(models):
    assert len(models)>=2 and len(set(models))==len(models) and all(m in MODELS for m in models)
    frozen = read(HERE/"frozen.json")
    records = {}
    inputs = {}
    for m in models:
        path = HERE/(m+"_paired.json")
        paired = read(path)
        assert paired["reviewed_sha"] == digest(HERE/(m+"_report.json"))
        inputs[m]=digest(path)
        for k,row in paired["rows"].items():
            case=records.setdefault(k,dict(stratum=row["stratum"],models={}))
            assert case["stratum"] == row["stratum"]
            b,d=row["brief"],row["detail"]
            case["models"][m]=dict(added_skip=b["read"]-d["read"],
                agreement=d["agrees"]-b["agrees"], replay_agreement=d["replay_agrees"]-b["replay_agrees"],
                agreement_beyond_replay=row["agreement_interaction"],
                history_cost_ms=row["change_prior_ms"], final_cost_ms=row["change_final_ms"],
                net_cost_ms=row["change_session_ms"], corroborated_agrees=d["corroborated_agrees"],
                supported_agrees=d["supported_agrees"], detail_skip=1-d["read"])
    assert set(records)==set(frozen["keys"]) and all(set(r["models"])==set(models) for r in records.values())
    groups={}
    for cohort,keys in frozen["cohorts"].items():
        rows={k:records[k] for k in keys}
        fields=next(iter(rows.values()))["models"][models[0]]
        contrasts={}
        for a,b in combinations(models,2):
            contrasts[a+" minus "+b]={f:interval({k:r["models"][a][f]-r["models"][b][f] for k,r in rows.items()},rows)
                                      for f in fields}
        patterns={}
        for f in fields:
            if "cost_ms" in f:continue
            patterns[f]=dict(sorted(Counter("/".join(str(r["models"][m][f]) for m in models) for r in rows.values()).items()))
        groups[cohort]=dict(n=len(rows),within_recording_contrasts=contrasts,patterns=patterns)
    path=HERE/("overlap_"+"_".join(models)+".json")
    write_fixed(path,dict(paired_files=inputs,cohorts_sha=digest(HERE/"frozen.json"),models=models,groups=groups,rows=records,
        note="Exploratory paired comparison after inspecting the first two model aggregates. Costs are measured on the shared workstation. Bounds resample recordings within original strata. Cross-reader agreement is not independent replication across recordings."))
    for cohort,g in groups.items():
        print(cohort,g["patterns"],g["within_recording_contrasts"][models[0]+" minus "+models[1]]["agreement_beyond_replay"])


if __name__=="__main__":
    summarize(sys.argv[1:])

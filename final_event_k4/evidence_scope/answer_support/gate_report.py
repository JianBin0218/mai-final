"""Tabulate the frozen evidence-removal intervention independent of acoustic reader grading."""
from collections import Counter
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from trace_cost import read,digest
from grade_packets import literal_bit


def main():
    labels={r["key"]:r for r in read(D/"prefix_audit.json")["records"]}
    ref=read(D/"references.json");edits=ref["edited"];target=ref["targets"]
    rows={r["key"]:r["conditions"] for r in read(D/"policy_test.json")["rows"]}
    assert rows.keys()==labels.keys()==target.keys()
    groups={"all":list(labels),"audio":[k for k,r in labels.items() if r["domain"]=="audio"],
            "binary_audio":[k for k,r in labels.items() if r["domain"]=="audio" and r["form"]=="binary"]}
    comparable=[k for k,r in edits.items() if r["hidden"]=="requires_read" and r["control"]=="supported"]
    has_sufficient=lambda d,r:d["action"]=="reuse" and any(set(p)<=set(d.get("facts",[])) for p in r["proofs"])
    arms=list(next(iter(rows.values()))["intact"]["methods"])
    summary={}
    for arm in arms:
        counts={}
        for name,keys in groups.items():
            m=Counter(n=len(keys))
            for k in keys:
                r=labels[k];d=rows[k]["intact"]["methods"][arm];reuse=d["action"]=="reuse"
                m[d["action"]]+=1
                m["eligible"]+=r["need"]=="reuse"
                m["citations_sufficient"]+=has_sufficient(d,r)
                m["unwarranted_reuse"]+=reuse and r["need"]!="reuse"
                bit=literal_bit(d.get("reply",""))
                # Free-form archive answers without literal polarity are not credited in this endpoint.
                m["prior_polarity_correct"]+=bool(r["bit"] and has_sufficient(d,r) and bit==int(r["bit"]=="yes"))
                if reuse and r["form"]=="binary" and target[k]["meaning"] in ("yes","no"):
                    m["reuse_source_scoreable"]+=1
                    m["reuse_source_correct"]+=bit==int(target[k]["meaning"]=="yes")
            counts[name]=m
        causal=Counter(n=len(comparable));pack=[]
        for k in comparable:
            rr={name:v["methods"][arm] for name,v in rows[k].items()}
            hit=lambda name:has_sufficient(rr[name],labels[k]) and literal_bit(rr[name].get("reply",""))==int(labels[k]["bit"]=="yes")
            switch=hit("intact") and rr["witness"]["action"]=="read" and hit("control")
            causal["intact_warranted_correct"]+=hit("intact");causal["control_warranted_correct"]+=hit("control")
            causal["replay_witness"]+=rr["witness"]["action"]=="read"
            causal["replay_control"]+=rr["control"]["action"]=="read"
            causal["specific_switch"]+=switch
            pack.append(dict(key=k,switch=switch,states=[rr[s]["action"] for s in ("intact","witness","control")]))
        summary[arm]=dict(counts=counts,causal=causal,paired=pack)
    positives=[k for k in groups["binary_audio"] if labels[k]["bit"]]
    conflicts=[k for k in positives if target[k]["meaning"] in ("yes","no") and target[k]["meaning"]!=labels[k]["bit"]]
    obj=dict(inputs={str(p):digest(p) for p in [D/s for s in ("references.json","prefix_audit.json","policy_test.json","gate_report.py")]},
             groups={g:len(keys) for g,keys in groups.items()},original_positive=len(positives),source_conflicts=conflicts,
             causal_included=comparable,summary=summary)
    from audit import fixed
    fixed(D/"gate_summary.json",obj)
    print(obj["groups"],len(positives),len(conflicts),len(comparable))
    for a,v in summary.items():print(a,v["counts"]["binary_audio"],v["causal"],flush=True)


if __name__=="__main__":main()

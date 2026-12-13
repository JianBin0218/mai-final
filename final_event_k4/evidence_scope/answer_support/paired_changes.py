"""Locate gains and losses against listening in supported, unsupported and replayed decisions."""
from collections import Counter
import sys

from reader_report import D, gather, reviewed, read, digest, fixed


def run(model):
    bank,models,labels,_=gather(model)
    grades=reviewed()
    table=read(D/f"reader_summary_{model}.json")["model"] if (D/f"reader_summary_{model}.json").exists() else read(D/"reader_summary.json")["models"][model]
    groups={}
    changes=[]
    for key,record in sorted(models[model].items()):
        label=labels[key]
        if (label["domain"],label["form"])!=("audio","binary"):continue
        arms=record["conditions"]["intact"]["arms"]
        reference=arms["listen"]
        for name,response in arms.items():
            cell=groups.setdefault(name,Counter())
            delta=int(grades[response["grade_key"]]=="fully")-int(grades[reference["grade_key"]]=="fully")
            action=response["action"]
            sufficient=action=="reuse" and any(set(p)<=set(response["facts"]) for p in label["proofs"])
            decision=("supported_reuse" if sufficient else "unsupported_reuse") if action=="reuse" else action
            cell[decision+"/"+{1:"gain",0:"tie",-1:"loss"}[delta]]+=1
            if delta:
                changes.append(dict(key=key,question=bank[response["grade_key"]]["question"],need=label["need"],
                                    arm=name,decision=decision,delta=delta,answer=response["grade_key"],listen=reference["grade_key"]))
    for name,cell in groups.items():
        target=table["intact/binary_audio/"+name]["fully"]["vs_listen"]
        difference=sum(v for k,v in cell.items() if k.endswith("/gain"))-sum(v for k,v in cell.items() if k.endswith("/loss"))
        assert sum(cell.values())==target["n"] and abs(target["delta"]-difference/target["n"])<1e-9
    fixed(D/f"paired_changes_{model}.json",dict(model=model,archive=digest(D/(model+".json")),
          audit=digest(D/"prefix_audit.json"),grades={k:grades[k] for k in sorted(bank)},groups=groups,changes=changes))


if __name__=="__main__":run(sys.argv[1])

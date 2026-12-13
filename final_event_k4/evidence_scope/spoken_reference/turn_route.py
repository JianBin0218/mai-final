"""Route between retaining an existing quotation and taking the observed human reply."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
import sys
import torch

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
sys.path.insert(0,str(D.parent))
from intake_meetings import transcripts, read, sha, fixed
from fact_reader import FactReader


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    model=FactReader("cpu")
    data=transcripts()
    cases=read(D/"quote_cases.json")
    outputs={}
    for k in cases:
        name,num=k.split("-")
        rows=data[name]
        i=next(i for i,r in enumerate(rows) if r["id"]==int(num))
        q=rows[i]
        earlier=[r for r in rows[:i] if q["start"]-45<=r["start"] and r["end"]<=q["start"]][-9:]
        questions=("Is the listener asking to hear what someone just said again?",
                   "Is the listener asking the other person to identify a specific referent?")
        while True:
            prefix="Earlier conversation:\n"+"\n".join(r["text"] for r in earlier)+"\nListener asks: "+q["text"]+"\n"
            prompts=[prefix+s+" Answer yes or no." for s in questions]
            if max(len(model.tok.encode(p,verbose=False)) for p in prompts)<=512:break
            earlier.pop(0)
        repeat,identify=model.verifies(prompts)
        outputs[k]=dict(repeat=repeat,identify=identify,learned=int(identify>repeat),
                        surface=int(bool(re.search(r"\bwhich\b",q["text"],re.I))))
    with (D/"quote_grades.csv").open() as f:grades={r["key"]:r["verdict"] for r in csv.DictReader(f)}
    report=defaultdict(dict)
    for kind in ("identity","repetition"):
        cohort={k:r for k,r in cases.items() if r["kind"]==kind}
        for method in ("previous","actual","surface","learned","oracle"):
            stats=Counter(n=len(cohort),requests=0,correct=0)
            for k,r in cohort.items():
                before,after=[grades[r["conditions"][m]["id"]]=="full" for m in ("previous","actual")]
                take=(after and not before if method=="oracle" else method=="actual"
                      if method in ("previous","actual") else bool(outputs[k][method]))
                stats["requests"]+=take
                stats["correct"]+=after if take else before
            report[kind][method]=stats
    obj=dict(inputs={p.name:sha(p) for p in [D/s for s in ("TURN_ROUTE.md","turn_route.py","quote_cases.json","quote_grades.csv")]},
             rows=outputs,counts=report)
    fixed(D/"turn_route.json",obj)
    print(report)

if __name__=="__main__":run()

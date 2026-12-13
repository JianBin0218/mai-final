import sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from development import data,fixed,sha,read,CACHE,OUT
from explicit_witness import check

def main():
    audits,truth=data()
    src=read(CACHE/"CAP.json");samp={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="dev"}
    hits=[]
    for k in audits:
        s=samp[k];turns=src[s["release_id"]];i=s["turn"]
        x=check([(t["question"],t["answer"]) for t in turns[:i]],turns[i]["question"])
        if x:
            r=truth.get(k)
            good=bool(r and r["answer"]==x["answer"] and set(map(int,r["citations"].split("+")))<=set(x["facts"]))
            hits.append(dict(key=k,good=good,**x))
    paths=[D/"WITNESS.md",D/"explicit_witness.py",Path(__file__),D/"sample.json",D/"frozen.json",OUT/"natural_crossover/select_pairs.py"]
    fixed(D/"witness_frozen.json",dict(files={str(p):sha(p) for p in paths},dev=hits))
    print(len(hits),sum(x["good"] for x in hits))
if __name__=="__main__":main()

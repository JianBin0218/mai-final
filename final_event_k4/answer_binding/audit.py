"""Independently count transitions using the raw logits and audit the original ridge banks."""
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from design import K, MODELS, SEEDS, U, files, inventory, read, save, setup, sha

D = Path(__file__).resolve().parent


def check_inputs():
    lock = setup()
    manifest = inventory()
    assert all(sha(Path(c["path"])) == c["wave"] for c in manifest)
    parents = read(K / "groups.json")
    esc = {str(r["src_file"]) for g in parents["test"] for r in g}
    train = {str(r["src_file"]) for g in parents["train"] for r in g}
    urban = {str(r["fsID"]) for g in read(U / "sources.json") for r in g}
    assert len(esc | train | urban) == 128+192+160
    return lock


def weights(m, seed):
    import torch
    _,axis,decoder = files(m,seed)
    bundle = torch.load(axis, weights_only=True, map_location="cpu")
    d,u = [bundle[k].numpy().astype(float) for k in ("axis","sham")]
    with np.load(decoder, allow_pickle=False) as a:
        return {k:(v.astype(float)@d, v.astype(float)@u) for k,v in zip(a["labels"],a["ridge"])}


def raw_vote(state, arm, order, target):
    a,b = state["logits"][arm][f"canonical/{target}/{order}"]
    return int(b>a) ^ order ^ 1


def count(m, local):
    design=read(D/"design.json")
    clips={c["path"]:c for c in design["clips"]}
    summary=read(D/m/"summary.json")
    banks={s:weights(m,s) for s in SEEDS} if local else {}
    report={}
    tables=[]
    for domain,n in (("ESC",32),("Urban",40)):
        groups=[]
        residuals=[]
        hashes=set()
        for g in range(n):
            file = D/m/f"{domain}-{g:02d}.json.gz"
            batch=json.loads(gzip.decompress(file.read_bytes()))
            group=Counter()
            assert len({tuple(clips[c["path"]]["bits"]) for c in batch["clips"]}) == 4
            assert len({tuple(clips[c["path"]]["stems"]) for c in batch["clips"]}) == 1
            for item in batch["clips"]:
                c=clips[item["path"]]
                assert c["fold"]==(0 if domain=="ESC" else 1+g//4)
                for state in item["states"]:
                    w=state["w"]
                    old=c["bits"][w]
                    targets=(2,3) if w < 2 else (0,1)
                    assert sum(c["bits"][t] for t in targets)==1
                    for arm,h in state["hashes"].items():
                        if arm=="original":
                            assert h not in hashes
                            hashes.add(h)
                    if local:
                        bank=banks[state["seed"]]
                        assert set(map(int,state["ridge"])) == {t for t in targets if c["stems"][t] in bank}
                        for t,scores in state["ridge"].items():
                            beta,control=bank[c["stems"][int(t)]]
                            for name,step in (("edit",state["shift"]*beta),("sham",state["control"]*control),
                                              ("center",-state["coord"]["canonical"]*beta)):
                                expected=scores["original"]+step
                                residuals.append((abs(expected-scores[name]), (expected>0)!=(scores[name]>0)))
                    for order in (0,1):
                        group["n"]+=1
                        group[f"old{old}"]+=1
                        for arm in ("edit","sham"):
                            transitions=[raw_vote(state,arm,order,t)-raw_vote(state,"original",order,t)
                                         for t in targets]
                            # A change of +2 or -2 requires two concordant flips.
                            hit = int(sum(transitions)==2-4*old)
                            group[arm]+=hit
                            group[f"{arm}_from{old}"]+=hit
                            group[f"{arm}_opposite"]+=int(sum(transitions)==4*old-2)
                            tie = any(a==b for a,b in (state["logits"][r][f"canonical/{t}/{order}"]
                                       for t in targets for r in ("original",arm)))
                            group[f"{arm}_tie"]+=int(tie)
                            group[f"{arm}_nontied"]+=hit*int(not tie)
            assert group["n"]==96 and group["old0"]==group["old1"]==48
            groups.append(group)
            tables.append(dict(model=m,domain=domain,group=g,**group))
        result=summary[domain]
        assert len(hashes)==result["states"]
        sums={k:sum(g[k] for g in groups) for k in groups[0]}
        for arm in ("edit","sham"):
            assert sums[arm]==result["counts"][arm+"_joint"]
        estimates={}
        rng=np.random.default_rng(20261212)
        b=32 if domain=="ESC" else 4
        weights_all=np.hstack([rng.multinomial(b,[1/b]*b,10000) for _ in range(n//b)])
        for suffix,denom in (("","n"),("_from0","old0"),("_from1","old1"),("_nontied","n")):
            rate=np.array([(g["edit"+suffix]-g["sham"+suffix])/g[denom] for g in groups])
            dist=np.sum(weights_all*rate[None,:],axis=1)/n
            estimates["gap"+suffix]=[float(rate.mean()),*np.quantile(dist,[.025,.975]).tolist()]
        np.testing.assert_allclose(estimates["gap"],result["estimates"]["diff_joint"],atol=1e-12)
        report[domain]=dict(counts=sums,estimates=estimates)
        if local:
            errors,differ=zip(*residuals)
            assert max(errors)<1e-4 and len(errors)==3*result["eligible"]
            report[domain]["linear_check"]=dict(n=len(errors),max_error=max(errors),different=int(sum(differ)))
    with (D/m/"groups.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(tables[0]))
        wr.writeheader()
        wr.writerows(tables)
    save(D/m/("audit.json" if local else "recount.json"),report)
    print(m,json.dumps(report,indent=1))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python assertions enabled")
    local="--sources" in sys.argv
    if local:
        print("Verified source groups, wave files, design and saved inputs",check_inputs())
    for model in MODELS:
        if "--qwen-only" in sys.argv and model!="qwen":
            continue
        count(model,local)

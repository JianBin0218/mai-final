"""Pair the two observed next questions, retaining literal and semantically valid opposite answers."""
from collections import Counter
import csv
from math import comb
from pathlib import Path
from followups import HERE,CACHE,read,digest,write_fixed,norm


def votes(name):
    with (HERE/name).open() as stream: rows=list(csv.DictReader(stream))
    table={r["key"]:r for r in rows}
    assert len(rows)==len(table)
    return table


def main():
    sample=read(HERE/"sample.json")
    cases=sample["cases"];raw=read(CACHE/"CAP.json")
    assert all(digest(Path(name))==v for name,v in sample["screen_sources"].items())
    nxt=votes("next_review.csv");reply=votes("reply_review.csv")
    assert set(cases)==set(nxt)==set(reply)
    assert all(r["any_sound"] in ("yes","no","uncertain") and r["note"] for r in reply.values())
    pairs=[]
    for pair in sample["pairs"]:
        a,b=pair["keys"];old=[]
        for k in (a,b):
            c=cases[k];turns=raw[c["release"]];i=c["turn"];assert norm(turns[i]["question"])==c["question"]
            old.append([(norm(t["question"]),norm(t["answer"])) for t in turns[:i]])
        assert (old[0]==old[1])==(pair["group"]=="same_history") and cases[a]["question"]==cases[b]["question"]
        assert cases[a]["opening"]=="yes" and cases[b]["opening"]=="no" and cases[a]["turn"]==cases[b]["turn"]
        pairs.append(dict(**pair,position=cases[a]["turn"],verified=(reply[a]["any_sound"],reply[b]["any_sound"])==("yes","no")))
    results={}
    for group in ("same_history","same_position"):
        for verified_only in (False,True):
            selected=[p for p in pairs if p["group"]==group and (p["verified"] or not verified_only)]
            tab={}
            for metric,field,label in (("new_acoustic_question","followup","detail"),("requires_positive_context","presupposes","affirmative"),
                                        ("asks_what_previous_answer_meant","followup","immediate_meaning"),
                                        ("asks_what_older_answer_meant","followup","earlier_meaning")):
                counts=Counter(tuple(nxt[k][field]==label for k in p["keys"]) for p in selected)
                u,v=counts[True,False],counts[False,True]
                n=u+v
                pval=min(1.,2*sum(comb(n,j) for j in range(min(u,v)+1))/(2**n))
                tab[metric]=dict(yes_only=u,no_only=v,both=counts[True,True],neither=counts[False,False],exact_two_sided=pval)
            results[group+("/semantic" if verified_only else "/literal")]=dict(n=len(selected),metrics=tab)
    changes={k:r for k,r in reply.items() if r["any_sound"]!=cases[k]["opening"]}
    out=dict(inputs={f:digest(HERE/f) for f in ("sample.json","next_review.csv","reply_review.csv","PROTOCOL.md")},
        groups=results,pairs=pairs,opening_discrepancies=changes,
        note="Within-pair signs describe two distinct human conversations. Exact sign tests are exploratory. Matching never equates speakers or recording contents. Most reviewed continuations ask about actions or visible objects.")
    write_fixed(HERE/"report.json",out)
    for k,r in results.items():print(k,r["n"],r["metrics"]["new_acoustic_question"],r["metrics"]["requires_positive_context"])


if __name__=="__main__":main()

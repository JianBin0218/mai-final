"""Held-out observed human repair behavior, with separate unclear-answer controls."""
from collections import Counter, defaultdict
import re
import sys
import time

import torch
from repairs import CACHE, HERE, OUT, read, sha, fixed
from actions import fact_action
from fact_reader import FactReader

EVIDENCE_GAP=re.compile(r"\b(?:not sure|don t know|cannot|can t|don t recognize|unclear|don t understand the language|do not understand the language|dont understand the language)\b")


def prompt(history,q):
    earlier="\n".join(f"User: {p}? Observer: {a}." for p,a in history)
    stem=(f"Conversation before the next user request:\n{earlier}\nCurrent request: {q}?\n"
          "The observer can inspect the scene. ")
    return [stem+"Would the observer need the user to specify which person, thing, or meaning is intended before attempting an answer? Answer yes or no.",
            stem+"Is the user's intended question clear enough to try answering, even if the answer might be unknown? Answer yes or no."]


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    model=FactReader("cpu")
    cfg=read(OUT/"settings.json")
    original=read(CACHE/"CAP.json")
    cases=read(HERE/"observed.json")
    rows=[]
    for r in cases["rows"]:
        if not r["heldout"]:continue
        turns=original[r["release_id"]]
        i=r["turn"]
        positive=r["observer"] in ("referent","meaning")
        negative=r["observer"]=="other" and bool(EVIDENCE_GAP.search(turns[i]["answer"]))
        if not positive and not negative:continue
        selections=[(i,"request" if positive else "unknown_evidence")]
        if positive and r["uptake"]=="resolved":
            selections.append((i+1,"resolved_followup"))
        for j,group in selections:
            hist=[(t["question"],t["answer"]) for t in turns[:j]]
            q=turns[j]["question"]
            tic=time.monotonic()
            obs=model.assess(hist,q)
            frozen=fact_action(obs,cfg,q)
            elapsed=1000*(time.monotonic()-tic)
            tic=time.monotonic()
            want,clear=model.verifies(prompt(hist,q))
            decisions=dict(frozen=frozen["action"]=="clarify",ungated=obs["ambiguous"]>=cfg["clarify_threshold"],
                           intent_comparison=want>clear)
            rows.append(dict(key=r["key"],group=group,history_size=len(hist),original_or_revised_turn=j,
                             observed_kind=r["observer"],domain=r["scope"],uptake=r["uptake"],decisions=decisions,
                             want=want,clear=clear,ambiguity=obs["ambiguous"],frozen_action=frozen["action"],
                             intent_ms=1000*(time.monotonic()-tic),frozen_ms=elapsed))
    counts=defaultdict(Counter)
    for r in rows:
        for group in ([r["group"],"request_"+r["observed_kind"]] if r["group"]=="request" else [r["group"]]):
            counts[group]["n"]+=1
            for policy,decision in r["decisions"].items():
                counts[group][policy]+=int(decision)
    output=dict(source_sha=sha(HERE/"observed.json"),settings_sha=sha(OUT/"settings.json"),
                script_sha=sha(HERE/"score_repairs.py"),counts=counts,rows=rows)
    path=HERE/"decisions.json"
    if path.exists():
        prev=read(path)
        assert prev["counts"]==counts and prev["script_sha"]==output["script_sha"]
        assert [r["decisions"] for r in prev["rows"]]==[r["decisions"] for r in rows]
    else:fixed(path,output)
    for group,c in counts.items():print(group,dict(c),flush=True)


if __name__=="__main__":run()

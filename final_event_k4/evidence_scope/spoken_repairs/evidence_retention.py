"""Trace target words from the source utterance, through the transcript, to each answer."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

from anchor_check import check_references, hits
from report import ARMS, MODELS, bank, clustered
from intake_meetings import HERE, read, fixed, sha


def run(model):
    assert model in MODELS
    source,anchors=check_references()
    recovery=read(HERE/"anchor_recovery.json")
    assert recovery["asr_sha"]==sha(HERE/"asr.json") and recovery["anchors_sha"]==sha(HERE/"anchors.json")
    windows={r["key"]:r for r in recovery["rows"]}
    original={r["key"]:r for r in source}
    packets,links=bank(models=(model,))
    report=read(HERE/f"report_{model}.json")
    assert report["input"]==sha(HERE/(model+".json")) and report["grades"].keys()==packets.keys()
    rows={}
    for link in links:
        k=link["key"];a=link["arm"];p=packets[link["id"]]
        query=p["question"]
        assert original[k]["question"]==query
        text={"last_transcript":"manual_last","full_transcript":"manual_full","asr_matched":"matched","asr_shifted":"shifted"}.get(a)
        input_hits=windows[k][text]["terms"] if text else None
        query_hits=hits(query,anchors[k]);reply_hits=hits(p["answer"],anchors[k])
        rows[k,a]=dict(meeting=link["meeting"],query_hits=query_hits,input_hits=input_hits,
                       reply_hits=reply_hits,grade=report["grades"][link["id"]],reply_id=link["id"])
    assert all((k,a) in rows for k in original for a in ARMS)
    groups={"all":sorted(original),"no_target_terms_in_query":[k for k in sorted(original) if not any(rows[k,"request"]["query_hits"])]}
    estimates={}
    for group,keys in groups.items():
        summary={}
        for a in ARMS:
            chosen=[rows[k,a] for k in keys]
            cells=Counter((None if r["input_hits"] is None else all(r["input_hits"]),all(r["reply_hits"]),r["grade"]=="supported") for r in chosen)
            summary[a]=dict(n=len(keys),terms_in_input=None if chosen[0]["input_hits"] is None else sum(all(r["input_hits"]) for r in chosen),
                terms_in_reply=sum(all(r["reply_hits"]) for r in chosen),supported=sum(r["grade"]=="supported" for r in chosen),
                cells=[dict(all_terms_in_input=i,all_terms_in_reply=o,supported=s,n=n) for (i,o,s),n in sorted(cells.items())])
        contrasts=[]
        for a,b in (("asr_matched","matched"),("asr_matched","asr_shifted"),("matched","shifted")):
            for metric in ("supported","terms_in_reply"):
                diffs=defaultdict(list)
                def score(r):return int(r["grade"]=="supported") if metric=="supported" else int(all(r["reply_hits"]))
                for k in keys:diffs[rows[k,a]["meeting"]].append(score(rows[k,a])-score(rows[k,b]))
                seq=[v for vs in diffs.values() for v in vs]
                contrasts.append(dict(arm=a,base=b,metric=metric,gains=seq.count(1),losses=seq.count(-1),**clustered(diffs)))
        estimates[group]=dict(arms=summary,contrasts=contrasts)
    fixed(HERE/f"retention_{model}.json",dict(files={p.name:sha(p) for p in (Path(__file__),HERE/f"report_{model}.json",HERE/"anchor_recovery.json",HERE/"anchor_check.py")},
          note="Stored anchors predate these answers. Literal inclusion does not imply sufficient meaning; absence can reflect a paraphrase. This grouping removes queries containing any predefined anchor, without using the response.",
          rows=[dict(key=k,arm=a,**v) for (k,a),v in rows.items()],groups=estimates))


if __name__=="__main__":run(sys.argv[1])

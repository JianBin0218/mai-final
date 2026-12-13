import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from screen import HERE, OUT, CACHE, ACOUSTIC,FAMILIES, read, write_fixed, digest, exclude, re, hash_id, json
D=Path(__file__).resolve().parent
SPEECH=re.compile(r"\b(?:what|which|understand|tell|clear|hear)\b.{0,48}\b(?:he|she|they|him|her|them|the (?:man|woman|people|voices?))\b.{0,28}\b(?:say\w*|said|speak\w*|talk\w*|language)\b|\b(?:what language|what (?:is|are) (?:said|being said))\b",re.I)
EVENT=re.compile(r"\b(?:that|this|those|these|same|other|first|second|last) (?:sound|noise|voice|song|music)s?\b|\b(?:what|where|which|how)\b.{0,28}\b(?:it|that|they|those|the (?:sound|noise|voice|song|music)s?)\b.{0,27}\b(?:com(?:e|ing) from|sound like|loud|last|continue|from)\b|\b(?:what|which) (?:is|was|are|were|made) (?:that|those|the) (?:sound|noise|song|music)s?\b",re.I)

def collect():
    src=CACHE/"CAP.json";mp={v:k for k,v in read(CACHE/"dict_charades_mapping.json").items()}
    assert digest(src)==read(OUT/"intake.json")["sha256"][src.name]
    used=exclude()|{v["video"] for f in (OUT/"human_multitopic/screen.json",HERE/"selection.json") for v in read(f)["cases"].values()}
    pools={"event":[],"speech":[]}
    for rid,turns in read(src).items():
        vid=mp[rid]
        if vid in used:continue
        for j in range(1,len(turns)):
            q=turns[j]["question"];g="speech" if SPEECH.search(q) else "event" if EVENT.search(q) else ""
            if not g:continue
            recent=[" ".join((t["question"],t["answer"])) for t in turns[max(0,j-3):j]]
            if not any(ACOUSTIC.search(t) for t in recent[-2:]):continue
            cues={k for k,r in FAMILIES.items() if any(r.search(t) and ACOUSTIC.search(t) for t in recent)}
            packet=[[t["question"],t["answer"]] for t in turns[:j]]+[[q]]
            pools[g].append((int(len(cues)<2),hash_id("target/"+vid+"-"+str(j)),vid,rid,j,packet))
    cases={};bank={};seen=set()
    for g,pool in pools.items():
        n=0
        for _,__,vid,rid,j,packet in sorted(pool):
            if vid in seen:continue
            seen.add(vid);k=hash_id("specific/"+json.dumps(packet,ensure_ascii=False))
            cases[k]=dict(video=vid,release=rid,turn=j,stratum=g);bank[k]=packet;n+=1
            if n==12:break
    assert len(bank)==len(cases)==len(seen) and not seen&used
    write_fixed(D/"selection.json",dict(cases=cases,excluded=len(used),pool_recordings={g:len({t[2] for t in p}) for g,p in pools.items()},inputs={str(p):digest(p) for p in (src,Path(__file__),D/"PROTOCOL.md",HERE/"prospective.json",HERE/"selection.json")}))
    write_fixed(D/"packets.json",dict(selection=digest(D/"selection.json"),rows=bank))
    return bank

if __name__=="__main__":
    bank=collect()
    for i,(k,rows) in enumerate(sorted(bank.items()),1):
        if int(sys.argv[1])<=i<=int(sys.argv[2]):
            print(i,k[:10])
            for j,t in enumerate(rows,1):print(j," | ".join(t))

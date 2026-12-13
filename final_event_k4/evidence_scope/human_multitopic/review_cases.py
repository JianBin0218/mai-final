import json,sys
from screen import HERE,read,digest,write_fixed


def run(mode,*args):
    d=read(HERE/"packets.json");assert d["screen"]==digest(HERE/"screen.json")
    bank=d["packets"];keys=sorted(bank);path=HERE/"reviews.jsonl"
    if mode=="show":
        for n in range(int(args[0]),int(args[1])+1):
            k=keys[n-1];print(n)
            for j,t in enumerate(bank[k],1):print(j," | ".join(t))
        return
    reviews={r["id"]:r for r in map(json.loads,path.read_text().splitlines())} if path.exists() else {}
    if mode=="append":
        staged=[]
        for n,line in enumerate(sys.stdin,int(args[0])):
            k=keys[n-1];assert k not in reviews
            form,anchor,proof,why,evidence=line.rstrip().split(" | ")
            assert form in ("visual","mixed","few","uncertain","DETAIL","REUSE","NEW","UNCLEAR") and why
            pkt=bank[k]; topics=[]
            for piece in evidence.split(" / "):
                if piece=="-":continue
                j,quote=piece.split(" ",1);j=int(j);assert 1<=j<len(pkt) and any(quote in s for s in pkt[j-1]),(n,piece)
                topics.append(dict(turn=j,quote=quote))
            assert len({(r["turn"],r["quote"]) for r in topics})==len(topics)
            refs=[int(s) for s in anchor.split(",") if s!="-"];facts=[int(s) for s in proof.split(",") if s!="-"]
            assert all(1<=j<len(pkt) for j in refs+facts)
            if form.isupper():assert len(topics)>=3 and bool(facts)==(form=="REUSE")
            else:assert not refs and not facts
            staged.append(dict(id=k,form=form,anchors=refs,proof=facts,why=why,prior_topics=topics))
        with path.open("a") as f:
            for r in staged:f.write(json.dumps(r,ensure_ascii=False)+"\n")
        print(len(staged),"reviewed")
    else:
        assert mode=="seal" and reviews.keys()==bank.keys() and len(path.read_text().splitlines())==len(bank)
        cases=read(HERE/"screen.json")["cases"]
        write_fixed(HERE/"eligibility.json",dict(screen=digest(HERE/"screen.json"),packets=digest(HERE/"packets.json"),
             review=digest(path),rows={cases[k]["key"]:dict(**cases[k],**reviews[k]) for k in keys}))


if __name__=="__main__":run(*sys.argv[1:])

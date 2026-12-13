import csv,json,sys
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from intake import OUT,CACHE
from shared_gate import write_fixed
from trace_cost import read,digest


def packets():
    data=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    keys={r["key"] for r in read(OUT/"complete_audit.json")["rows"] if r["domain"]=="AUDIO"}
    mapped={};bank={}
    for r in read(OUT/"sample.json")["samples"]:
        if r["key"] not in keys:continue
        n=r["turn"];d=data[r["release_id"]]
        pkt=[[t["question"],t["answer"]] for t in d[:n]]+[[d[n]["question"]]]
        ident=sha256(("topics/v1/"+json.dumps(pkt,ensure_ascii=False)).encode()).hexdigest()[:20]
        assert ident not in bank
        bank[ident]=pkt;mapped[ident]=r
    assert len(bank)==len(keys)==186
    write_fixed(HERE/"packets.json",dict(protocol=digest(HERE/"PROTOCOL.md"),packets=bank))
    return bank,mapped


def main(mode,*args):
    bank,mapped=packets()
    if mode=="show":
        for i,k in enumerate(sorted(bank),1):
            if int(args[0])<=i<=int(args[1]):
                print(i,k)
                for n,turn in enumerate(bank[k],1):print(str(n)+"."," | ".join(turn))
        return
    path=HERE/"review.jsonl"
    old={r["id"]:r["topics"] for r in map(json.loads,path.read_text().splitlines())} if path.exists() else {}
    if mode=="append":
        n=int(args[0])
        staged=[]
        for j,line in enumerate(sys.stdin):
            k=sorted(bank)[n+j-1];assert k not in old
            topics=[]
            for chunk in line.strip().split(" / "):
                if not chunk or chunk=="-":continue
                turn,phrase=chunk.split(" ",1);turn=int(turn)
                assert 1<=turn<=len(bank[k]) and any(phrase in part for part in bank[k][turn-1]),(n+j,chunk)
                topics.append(dict(turn=turn,quote=phrase))
            assert len({(v["turn"],v["quote"]) for v in topics})==len(topics)
            staged.append(dict(id=k,topics=topics))
        with path.open("a") as f:
            for r in staged:f.write(json.dumps(r,ensure_ascii=False)+"\n")
        print(len(old)+len(staged),"reviewed")
    elif mode=="seal":
        assert set(old)==set(bank) and len(path.read_text().splitlines())==len(bank)
        result={}
        for k,ls in old.items():
            n=len(bank[k]);r=mapped[k]
            result[r["key"]]=dict(id=k,stratum=r["stratum"],before=sum(x["turn"]<n for x in ls),including_question=len(ls),evidence=ls)
        write_fixed(HERE/"coverage.json",dict(review=digest(path),packets=digest(HERE/"packets.json"),rows=result))
    else:raise ValueError(mode)


if __name__=="__main__":main(*sys.argv[1:])

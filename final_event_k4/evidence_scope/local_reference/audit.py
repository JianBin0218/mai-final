from collections import Counter
import csv
import sys
from screen import HERE,CACHE,read,digest,write_fixed

def lock():
    p=read(HERE/"packets.json")
    assert p["selection"]==digest(HERE/"selection.json")
    ids={k[:10]:k for k in p["rows"]}
    records={}
    for prefix, label, turn, quote, why in csv.reader((HERE/"review.tsv").open(),delimiter="\t"):
        k=ids[prefix]; turns=p["rows"][k]; turn=int(turn)
        assert k not in records and why and label in {"resolved","standalone","ambiguous","insufficient","mixed","visual"}
        if turn or quote: assert 0<turn<len(turns) and quote in " ".join(turns[turn-1])
        if label=="resolved": assert quote
        records[k]=dict(label=label,turn=turn,quote=quote,reason=why)
    assert records.keys()==p["rows"].keys()
    write_fixed(HERE/"prospective.json",dict(packets=digest(HERE/"packets.json"),review=digest(HERE/"review.tsv"),reviewer="one retrospective model reader, blinded to target and downstream replies",counts=dict(Counter(r["label"] for r in records.values())),rows=records))
    return records

def unmask():
    rows=lock(); sel=read(HERE/"selection.json")["cases"]; src=read(CACHE/"CAP.json")
    replies={k:src[r["release"]][r["turn"]]["answer"] for k,r in sel.items()}
    write_fixed(HERE/"replies.json",dict(prospective=digest(HERE/"prospective.json"),rows=replies))
    for k,r in sorted(rows.items()):
        print(k[:10],r["label"],replies[k])

if __name__=="__main__":
    if sys.argv[1]=="unmask":unmask()
    else:lock()

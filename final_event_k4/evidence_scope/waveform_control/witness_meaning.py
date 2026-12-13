"""Complete-answer sensitivity for every source question portable under the frozen parser."""
from collections import Counter
from hashlib import sha256
import csv,json,sys
from study import HERE,OUT,MODELS,ARMS,digest,read,write_fixed
from grade_packets import literal_bit

def run(mode):
    witness=read(HERE/"donor_witnesses.json")
    prior=read(HERE/"donor_observer_results.json")
    assert prior["witness"]==digest(HERE/"donor_witnesses.json")
    grades={};files={}
    for p in (OUT/"natural_crossover/meaning_review.csv",OUT/"native_replay/review.csv",HERE/"witness_meaning.csv"):
        if p.is_file():
            files[p.name]=digest(p)
            for r in csv.DictReader(p.open()):
                assert grades.setdefault(r["id"],r["polarity"])==r["polarity"]
    packets={};links={}
    for m in MODELS:
        p=HERE/(m+".json");assert digest(p)==prior["archives"][m];r=read(p)
        for k,c in witness["cases"].items():
            for arm in ARMS:
                packet=dict(question=c["question"],reply=r["rows"][k]["arms"][arm]["answer"])
                key=sha256(json.dumps(packet,sort_keys=True).encode()).hexdigest()
                assert packets.setdefault(key,packet)==packet
                links[m,k,arm]=key
    pending=sorted(packets.keys()-grades.keys())
    if mode=="pack":
        write_fixed(HERE/"witness_meaning_packets.json",dict(prior=digest(HERE/"donor_observer_results.json"),packets=packets))
        for i in pending:print(i,json.dumps(packets[i]))
        return
    assert not pending and read(HERE/"witness_meaning_packets.json")["packets"]==packets
    tables={};item={}
    for m in MODELS:
        groups={};item[m]={}
        for k,c in witness["cases"].items():
            meanings={a:grades[links[m,k,a]] for a in ARMS}
            assert set(meanings.values())<={"yes","no","unclear"}
            item[m][k]=dict(source=c["original"],other=c["other"],group=c["group"],pair=c["pair"],meanings=meanings,ids={a:links[m,k,a] for a in ARMS})
        for group in ("all","opposite","same","missing"):
            rs=[r for r in item[m].values() if group=="all" or r["group"]==group]
            counts=Counter();shift=Counter()
            for r in rs:
                a=r["meanings"]["aligned"];b=r["meanings"]["donor"]
                for arm in ARMS:
                    ans=r["meanings"][arm]; key=r["ids"][arm]
                    counts[arm+"_original_correct"]+=ans==r["source"]
                    lit=literal_bit(packets[key]["reply"]);lit={None:"unclear",1:"yes",0:"no"}[lit]
                    shift[arm]+=lit!=ans
                if r["other"] in ("no","yes"):
                    counts["both_correct"]+=a==r["source"] and b==r["other"]
                    counts["donor_own_correct"]+=b==r["other"]
                    counts["correct_flip"]+=r["source"]!=r["other"] and a==r["source"] and b==r["other"]
                    counts["wrong_flip"]+=r["source"]!=r["other"] and a==r["other"] and b==r["source"]
                    counts["unclear_present"]+="unclear" in (a,b)
                counts["definite_flips"]+=a!=b and "unclear" not in (a,b)
            groups[group]=dict(n=len(rs),pairs=len({r["pair"] for r in rs}),counts=dict(counts),literal_changes=dict(shift))
        tables[m]=groups
    write_fixed(HERE/"witness_meaning_results.json",dict(prior=digest(HERE/"donor_observer_results.json"),review_files=files,implementation=digest(HERE/"witness_meaning.py"),tables=tables,rows=item))
if __name__=="__main__":run(sys.argv[1])

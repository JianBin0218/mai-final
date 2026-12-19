"""Prepare a bilingual offline replay. The payload is limited to question text and native decisions."""
import argparse
import os
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parents[1]/"four_query"
sys.path.insert(0,str(Q))
sys.path.insert(1,str(Q.parent/"coupling"))
from cohorts import read, sha, get_scores
from rates import metrics
from selection import MODELS, SEEDS


def encode(value):
    """Preserve exact ties separately. A wins in the reader."""
    a,b = value[...,0],value[...,1]
    return np.where(a==b,b"=",np.where(a>b,b"A",b"B")).tobytes().decode("ascii")


def dataset(m,root):
    scores,meta = get_scores(root/f"{m}-fresh.npz")
    outcome = read(Q/"results.json")["models"][m]["fresh"]["all"]
    methods = dict(matched=scores["matched"],old4=scores["old4"],full=scores["full"],
                   current=scores["intervention"][:,:,:,:,0],fixed=scores["fixed"])
    return methods,outcome["source"],meta["scores"]


def transfer(m,root):
    ref,a = get_scores(root/"transfer"/f"{m}-reference.npz")
    scores,b = get_scores(root/"width"/f"{m}-transfer.npz")
    assert a["identity"]==b["ingestion"]["identity"] and a["packet_id"]==b["ingestion"]["packet_id"]
    outcome = read(Q/"transfer.json")["models"][m]["estimates"]
    methods = dict(matched=ref["matched"],frame=scores["frame"],keys=scores["keys"],
                   values=scores["values"],fixed=scores["full_width"])
    return methods,outcome["source"],a["scores"]+" · "+b["scores"]


def payload(groups,build_data,seeds=SEEDS):
    data = dict(groups=groups,seeds=list(seeds),models={})
    for m in MODELS:
        arrays,summary,stamp = build_data(m)
        table = {}
        for name,logits in arrays.items():
            assert np.isfinite(logits).all() and len(logits)==len(groups)
            assert logits.shape[1] in (1,len(seeds))
            v = metrics(logits)
            if summary:
                key = "" if name=="fixed" else name+"_"
                for field in ("M","P","single"):
                    assert abs(v[field].mean()*100-summary[key+field][0])<1.e-9
            table[name] = dict(n=logits.shape[1],letters=encode(logits),
                               m=v["M"].mean()*100,p=v["P"].mean()*100)
        ci = {k:summary[k] for k in ("delta_M","delta_P","P","single")}
        for name,ref in table.items():
            if name=="fixed":
                continue
            effect = summary["vs_"+name]
            assert abs(effect[0]-(table["fixed"]["p"]-ref["p"]))<1.e-9
            ci["vs_"+name] = effect
        data["models"][m] = dict(readers=table,sha=stamp,ci=ci)
    return data


def render(info,out):
    tpl = (HERE/"viewer.tpl").read_text()
    assert tpl.count("@@PAYLOAD@@")==1
    raw = json.dumps(info,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    if "audio" in info["fresh"]["groups"][0]:
        tpl = tpl.replace("default-src 'none';", "default-src 'none'; media-src file:;")
    out.write_text(tpl.replace("@@PAYLOAD@@",raw))
    print("Offline pairs",out,sum(len(v["groups"]) for v in info.values()),"quartets",len(SEEDS),"fits",sha(out))


def script(study,held,out):
    from decimal import Decimal, ROUND_HALF_UP
    def number(v,signed=False):
        z = Decimal(str(v)).quantize(Decimal(".1"),rounding=ROUND_HALF_UP)
        return (("+" if signed and z>0 else "")+str(z)).replace("-","−")
    data = {"groups":str(study["sources"]["groups"])}
    agreement = read(Q/"prediction_check.json")["models"]
    natural = read(Q/"evidence/natural/results.json")["models"]
    for m,code in (("qwen","q"),("dasheng","d")):
        row = study["models"][m]
        data[code+"_same"] = number(agreement[m]["first"]["oppose"]["agreement"]["mean"])
        data[code+"_lab"] = number(natural[m]["evaluation"]["full"]["summary"]["labels"]["redirect_pair"]["mean"])
        values = row["fresh"]["all"]["source"]
        for key,field in (("p","P"),("old","matched_P"),("dm","delta_M")):
            data[code+"_"+key] = number(values[field][0],field=="delta_M")
        data[code+"_un"] = number(held["models"][m]["estimates"]["source"]["P"][0])
        data[code+"_frame"] = number(held["models"][m]["estimates"]["source"]["frame_P"][0])
    for short,key in (("q_keys","keys_P"),("q_values","values_P")):
        data[short] = number(held["models"]["qwen"]["estimates"]["source"][key][0])
    data["held"] = str(held["sources"]["groups"])
    data["names"] = str(len(held["sources"]["labels"]))
    text = (HERE/"speaker.tpl").read_text()
    for k,v in data.items():
        assert text.count("@@"+k+"@@")==2
        text = text.replace("@@"+k+"@@",v)
    assert "@@" not in text
    out.write_text(text)


def listening(groups,data,split):
    """A private page next to the cached test recordings, with relative URLs and no server."""
    folder = HERE/"build"
    folder.mkdir(exist_ok=True)
    recordings = (Q/"build"/split/"mixtures").resolve()
    for g,row in zip(groups,data["groups"],strict=True):
        clips = []
        for c in g["clips"]:
            path = (HERE.parents[2]/c["path"]).resolve()
            assert path.parent==recordings and path.suffix==".wav"
            assert sha(path)==c["wave"] and row["stems"]==c["stems"]
            clips.append(os.path.relpath(path,folder))
        assert len(set(clips))==4
        row["audio"] = clips



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen",action="store_true",help="Link local recordings for both studies in build/listen.html")
    args = parser.parse_args()
    root = Q/"evidence"
    studies,lists = {},{}
    for split,source,make in (("fresh",root,dataset),("transfer",root/"transfer",transfer)):
        groups = read(source/"mixtures.json")["groups"]
        lists[split] = groups
        parents = read(source/"parents.json")["groups"]
        names = []
        for g in groups:
            raw = parents[g["index"]]
            assert all(c["stems"]==[r["stem"] for r in raw] for c in g["clips"])
            names.append(dict(index=g["index"],stems=[r["stem"] for r in raw]))
        studies[split] = payload(names,lambda m:make(m,root))
    render(studies,HERE/"four.html")
    script(read(Q/"results.json"),read(Q/"transfer.json"),HERE/"speaker.html")
    if args.listen:
        for split,data in studies.items():
            listening(lists[split],data,split)
        render(studies,HERE/"build/listen.html")


if __name__=="__main__":
    main()

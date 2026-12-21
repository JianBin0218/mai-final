"""Prepare a bilingual offline replay. Audio is linked only in the optional local build."""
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


def cue_payload(table,name,raw,record=None,first=0):
    from review_cues import grids,gain
    from review_region import interval
    condition="equal" if name.startswith("early") else ("fixed" if name in ("omit","blind") else name)
    assert condition in ("matched","equal","selected","cued","tuned","fixed")
    if name in ("cued","tuned"):
        raw=raw[:,:,:,:,:3]
    z=grids(raw,condition)[:,first:]
    raw=raw[:,first:]
    v=gain(z)
    if record:
        for key,value in v.items():
            assert abs(100*value.mean()-record[key]["mean"])<1.e-8
    fields=("gain","S","outside","gain_I","gain_B","gain_E","vs_oracle")
    item=dict(n=raw.shape[1],letters=encode(raw),
              m=v["M"].mean()*100,p=v["P"].mean()*100)
    if condition!="fixed":
        item["diagnostic"]={k:v[k].mean()*100 for k in fields}
        d=item["diagnostic"]
        lo,hi=interval(item["m"],item["p"],d["S"],100)
        assert lo<=0 and lo-1.e-8<=d["gain_I"]<=hi+1.e-8
        item["limits"]=[lo,hi]
        # Count invariant failures directly, including unchanged wrong flips.
        failed=[]
        for t in range(4):
            for h in range(2):
                i,j=(h,2+h) if t<2 else (2*h,2*h+1)
                pos,neg=(i,j) if t%2==0 else (j,i)
                a,b=z[:,:,pos,t,1:],z[:,:,neg,t,1:]
                same=(a[:,:,0]==a[:,:,1])&(b[:,:,0]==b[:,:,1])
                failed.append(same&~(a[:,:,0]&~b[:,:,0]))
        fail=100*float(np.mean(failed))
        d["D"]=fail
        dmin=max(-item["p"],item["m"]+fail-100)
        dmax=min(fail,item["m"],100+item["m"]-2*item["p"]-fail)
        assert lo-1.e-8<=dmin<=d["gain_I"]+1.e-8 and d["gain_I"]<=dmax+1.e-8<=hi+2.e-8
        item["limits_d"]=[dmin,dmax]
        if record:
            item["intervals"]={k:record[k]["crossed"] for k in ("gain","outside","gain_I")}
    if name in table:
        for k in ("letters","n","p","m"):
            assert table[name][k]==item[k]
    table[name]=item
    return v


def add_discovery(data,root):
    for m in MODELS:
        raw,proof=get_scores(root/f"{m}-fresh.npz")
        readers=data["models"][m]["readers"]
        assert data["models"][m]["sha"]==proof["scores"]
        cue_payload(readers,"matched",raw["matched"])
        cue_payload(readers,"cued",raw["intervention"])
        baseline=read(Q/"results.json")["models"][m]["fresh"]["all"]["source"]
        data["models"][m]["ci"]["vs_cued"]=baseline["vs_earlier"]
        assert abs(readers["cued"]["p"]-baseline["earlier_P"][0])<1.e-9
        assert readers["cued"]["m"]==readers["current"]["p"]
        assert abs(baseline["vs_earlier"][0]+readers["cued"]["p"]-readers["fixed"]["p"])<1.e-9
        data["models"][m]["readers"]={k:readers[k] for k in
                          ("matched","old4","full","cued","current","fixed")}


def confirmation(groups,root):
    from review_lock import check_scores
    from review_report import reweight
    cohort=read(root/"review/controlled.json")["splits"]["confirmation"]["models"]
    data=dict(groups=groups,seeds=list(SEEDS),models={})
    for m in MODELS:
        raw,stamp=check_scores(m,"confirmation")
        assert stamp==cohort[m]["scores"]
        estimates=cohort[m]["all"]
        def interval(v):
            return [v["mean"],*v["crossed"]]
        old=estimates["matched"]
        ci=dict(delta_M=interval(old["fixed_minus_M"]),delta_P=interval(old["fixed_minus_P"]),
                P=interval(estimates["fixed"]["P"]),single=interval(estimates["fixed"]["single"]))
        table={}
        for name in ("matched","equal","selected","cued","tuned","fixed"):
            cue_payload(table,name,raw[name],estimates[name])
            if name!="fixed":
                ci["vs_"+name]=interval(estimates[name]["fixed_minus_P"])
                ci["orig_"+name]=interval(estimates[name]["fixed_minus_M"])
        data["models"][m]=dict(readers=table,sha=stamp,ci=ci,mix=reweight(cohort[m],m))
    return data


def mixed_test(groups,raw,models,scores,replication,controls):
    """Two views of one held-out set. Preserve the two different fit populations."""
    from mix_design import GRID,arm
    from review_cues import Quartets
    static=("omit","blind","fixed")
    first=0 if replication else 1
    seeds=list(SEEDS[first:])
    draw=Quartets(len(groups),len(seeds))
    data=dict(groups=[dict(index=g["index"],stems=g["clips"][0]["stems"]) for g in groups],
              seeds=seeds,models={})
    assert len(groups)==48 and [r["index"] for r in data["groups"]]==list(range(48))
    for m in MODELS:
        x=models[m]
        tab={}
        values={}
        names=["cued",arm(0),"fixed"] if replication else [*(arm(k) for k in GRID),*static]
        focus="cued" if replication else arm(x["choice"]["selected"])
        main=x["all_six" if replication else "primary"]
        assert seeds==main["seeds"]
        for name in names:
            v=cue_payload(tab,name,raw[m][name],first=first)
            values[name]=v
            if name in ("omit","blind"):
                ref=controls[m]["primary"]["levels"][name]
            else:
                ref=x["cued"]["all"] if name=="cued" else main["levels"][name]
            item=tab[name]
            assert abs(item["m"]-ref["M"]["mean"])<1.e-8
            assert abs(item["p"]-ref["P"]["mean"])<1.e-8
            if "D" in ref and name not in static:
                assert abs(item["diagnostic"]["D"]-ref["D"]["mean"])<1.e-8
            if name not in static:
                item["intervals"]={}
                for key in ("gain","outside","gain_I"):
                    if key in ref:
                        item["intervals"][key]=ref[key]["paired"]
                        assert abs(item["diagnostic"][key]-ref[key]["mean"])<1.e-8
                    else:
                        item["intervals"][key]=draw.interval(v[key])["crossed"]
        ci={}
        for name in names[:-1]:
            for metric,prefix in (("M","orig_"),("P","vs_")):
                diff=draw.interval(values["fixed"][metric],values[name][metric])
                ci[prefix+name]=[diff["mean"],*diff["independent"]]
                if not replication and name in (arm(0),focus):
                    which="fixed_zero" if name==arm(0) else "fixed_selected"
                    check=main["contrasts"][which][metric]
                    np.testing.assert_allclose(ci[prefix+name],[check["mean"],*check["independent"]],rtol=0,atol=1.e-8)
        d=dict(readers=tab,sha=scores[m],ci=ci,focus=focus)
        if replication:
            d["sensitivity"]=dict(weighted=x["cued"]["equal_name"]["outside"],
                                  omit=x["cued"]["omit"]["17"]["outside"],
                                  first=x["cued"]["first_block"]["outside"])
        else:
            unprompted=controls[m]["primary"]
            no_stem={}
            for key in ("omit","blind"):
                no_stem[key]={}
                for field in ("M","P"):
                    z=unprompted["contrasts"][key][field]
                    alt=draw.interval(values[key][field],values[arm(0)][field])
                    no_stem[key][field]=[z["mean"],*z["paired"]]
                    np.testing.assert_allclose(no_stem[key][field],[alt["mean"],*alt["crossed"]],rtol=0,atol=1.e-8)
            delta=unprompted["training"]
            alt=draw.interval(values["blind"]["P"],values["omit"]["P"])
            np.testing.assert_allclose([delta["mean"],*delta["paired"]],[alt["mean"],*alt["crossed"]],rtol=0,atol=1.e-8)
            tests={}
            for key in ("policy","fixed_selected","fixed_zero"):
                contrast=main["contrasts"][key]
                coupling=contrast["fit_scheme"]
                def endpoints(kind):
                    return [contrast[name]["paired" if name=="level" and kind=="independent" else kind][0]
                            for name in ("M","P","level")]
                tests[key]=[endpoints("groups"),endpoints(coupling)]
                for (lo,p_gain,single),kind in zip(tests[key],("groups",coupling),strict=True):
                    assert (lo>=-5 and p_gain>0 and single>50)==contrast["rules"][kind]["pass_all"]
            d["control_sha"]=controls[m]["scores"]
            d["training"]=dict(tests=tests,controls=no_stem,refit=[delta["mean"],*delta["paired"]],
                  grid=x["choice"]["grid"],selected=focus,compromise=arm(x["choice"]["compromise"]),
                  changes={r:{metric:[v["mean"],*v["paired"]] for metric,v in cells.items()}
                           for r,cells in main["against_zero"].items()},
                  retains_zero=all(main["contrasts"]["fixed_zero"]["rules"][key]["M"] for key in ("groups","independent")),
                  decisions=main["decisions"],frontier=main["frontier"]["lower"],
                  fixed=main["levels"]["fixed"]["P"]["paired"])
        data["models"][m]=d
    return data


def new_tests(root,lists,studies):
    from mix_lock import locked,results
    key=locked()
    doc=read(root/"mix/results.json")
    assert doc["lock"]==key
    groups=read(root/"mix/waves.json")["groups"]
    raw={m:results(m,"new",key) for m in MODELS}
    assert all(sha(root/f"mix/{m}-new.npz")==doc["scores"][m] for m in MODELS)
    from mix_blind_stats import verify_scores
    from mix_blind import locked as blind_lock
    from mix_between import locked as finer_lock
    locks=(key,finer_lock(),blind_lock())
    control=read(root/"mix/blind/results.json")
    assert control["control"]==locks[2] and control["primary"]==key
    for m in MODELS:
        raw[m].update(verify_scores(m,locks,False))
        assert sha(root/f"mix/blind/{m}-new.npz")==control["models"][m]["scores"]
    for split in ("mixed","replication"):
        lists[split]=groups
        studies[split]=mixed_test(groups,raw,doc["models"],doc["scores"],split=="replication",control["models"])
    usage=read(root/"mix/use.json")
    assert usage["lock"]==key and usage["original"]==sha(root/"mix/results.json")
    assert usage["draws"]==20000 and usage["minimum"]==19500
    for m,record in studies["mixed"]["models"].items():
        assert sorted(record["training"]["changes"])==usage["recipes"]
        record["usage"]=usage["models"][m]["primary"]


def stability_summary(root,earlier):
    """Keep the 30 further Qwen runs separate from all original intervals."""
    directory=root/"review/stability"
    doc=read(directory/"results.json")
    assert doc["lock"]==sha(directory/"lock.json")
    for split in ("original","stress"):
        assert doc["samples"]["thirty"][split]["scores"]==sha(directory/f"{split}.npz")
    old=doc["samples"]["ten"]
    new=doc["samples"]["thirty"]
    assert old["original"]["per_fit"]["lab"]==[x["lab"] for x in earlier]
    assert old["original"]["per_fit"]["wide"]==[x["wide"] for x in earlier]
    assert [v["seed"] for v in new["training"]["wide"]]==list(range(4101,4131))
    fits=[]
    rates=new["original"]["per_fit"]
    for j,t in enumerate(new["training"]["wide"]):
        fits.append(dict(seed=t["seed"],train=t["train"],dev=t["development"],wide=rates["wide"][j],lab=rates["lab"][j]))
    assert [r["seed"] for r in fits if r["train"]<=50]==new["timing"]["wide"]["flags"]==[4124]
    assert not new["timing"]["reference"]["flags"]
    result=dict(fits=fits,upper=100*new["timing"]["wide"]["upper95"],attempts=new["timing"]["wide"]["attempts"])
    for split in ("original","stress"):
        c=new[split]["contrasts"]["original"]
        result[split]={k:[v["mean"],*v["independent"]] for k,v in c.items()}
        result[split]["onlyExchanges"]=[c["first"]["mean"],*c["first"]["exchanges"]]
    return result


def natural_summary(root,body):
    """A separate endpoint. No heard labels or repeated fits are treated as extra files."""
    from review_numbers import ten_trajectories
    legacy=read(root/"natural/results.json")
    result={}
    for m in MODELS:
        old=legacy["models"][m]["evaluation"]["full"]
        law=read(root/f"review/{m}-six-law.json")
        assert law["prior"]==sha(root/"natural/results.json")
        before=old["contrasts"]["labels-matched"]["match_pair"]
        def ci(val,mode="independent"):
            return [val["mean"],*val[mode]]
        def test(record):
            return {k:ci(c["contrasts"]["original"]) for k,c in record.items()}
        d=body[m]
        v={k:test(d[k]) for k in ("six","ten","sixteen","stress")}
        current=d["ten"]["standard"]
        wide=ci(current["contrasts"]["adapt"])
        raw=ci(current["contrasts"]["raw"])
        lower=[r["limits"][0] for r in law["by_alignment"]]
        assert len(lower)==720 and sum(x>=-5 for x in lower)==law["passing"]
        assert abs(before["mean"]-law["mean"])<1.e-7
        assert abs(before["mean"]-v["six"]["standard"][0])<1.e-7
        result[m]=dict(original=ci(before,"crossed"),paired=[law["mean"],*law["paired"]],
                    independent=[law["mean"],*law["independent"]],limits=lower,
                    tests=v,wide=wide,raw=raw,fits=ten_trajectories(root.parent,m),
                    onlyExchanges=ci(current["contrasts"]["original"],"exchanges"),
                    extra={k:ci(z["Lab_minus_M"]) for k,z in d.get("expanded",{}).get("original",{}).items()})
    result["qwen"]["stability"]=stability_summary(root,result["qwen"]["fits"])
    return result


def render(info,out,field=None):
    tpl = (HERE/"viewer.tpl").read_text()
    assert tpl.count("@@PAYLOAD@@")==1
    raw = json.dumps(info,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    if "audio" in info["fresh"]["groups"][0]:
        tpl = tpl.replace("default-src 'none';", "default-src 'none'; media-src file:;")
    assert tpl.count("@@NATURAL@@")==1
    scores=json.dumps(field or {},ensure_ascii=False,separators=(",",":"),allow_nan=False)
    assert "<" not in scores
    out.write_text(tpl.replace("@@PAYLOAD@@",raw).replace("@@NATURAL@@",scores))
    print("Offline pairs",out,sum(len(v["groups"]) for k,v in info.items() if k!="replication"),
          "distinct quartet groups",len(info),"controlled views",sha(out))


def script(held,out,mixed=None):
    from decimal import Decimal, ROUND_HALF_UP
    def number(value,signed=False,places=1):
        z=Decimal(str(value)).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP)
        if z==0:
            z=abs(z)
        return (("+" if signed and z>0 else "")+str(z)).replace("-","−")
    study=read(Q/"evidence/review/controlled.json")["splits"]["confirmation"]["models"]
    natural=read(Q/"evidence/review/human.json")["models"]
    agreement=read(Q/"prediction_check.json")["models"]
    if mixed is None:
        mixed=read(Q/"evidence/mix/results.json")["models"]
    data=dict(groups=str(study["qwen"]["groups"]),names=str(len(held["sources"]["labels"])))
    for m,code in (("qwen","q"),("dasheng","d")):
        assert study[m]["groups"]==40
        row=study[m]["all"]
        data[code+"_same"]=number(agreement[m]["first"]["oppose"]["agreement"]["mean"])
        data[code+"_gain"]=number(row["cued"]["gain"]["mean"],True)
        data[code+"_inv"]=number(row["cued"]["gain_I"]["mean"],True)
        data[code+"_dm"]=number(row["equal"]["fixed_minus_M"]["mean"],True)
        x=mixed[m]
        k=x["choice"]["selected"]
        z=x["primary"]["levels"]
        data[code+"_train"]=f"{k*6.25:g}"
        data[code+"_eP"]=number(z[f"early{k:02d}"]["P"]["mean"])
        data[code+"_fxP"]=number(z["fixed"]["P"]["mean"])
        data[code+"_newinv"]=number(x["cued"]["all"]["gain_I"]["mean"],True)
        data[code+"_lb"]=number(natural[m]["ten"]["standard"]["contrasts"]["original"]["independent"][0],True,2)
    for key,field in (("q_un","P"),("q_frame","frame_P")):
        data[key]=number(held["models"]["qwen"]["estimates"]["source"][field][0])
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
    folder_key={"confirmation":"review/confirmation","mixed":"mix/test","replication":"mix/test"}.get(split,split)
    recordings = (Q/"build"/folder_key/"mixtures").resolve()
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
    os.chdir(HERE.parents[2])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen",action="store_true",help="Link local recordings for all studies in build/listen.html")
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
    add_discovery(studies["fresh"],root)
    groups=read(root/"review/waves.json")["groups"]
    names=[dict(index=g["index"],stems=g["clips"][0]["stems"]) for g in groups]
    assert len(names)==40 and [r["index"] for r in names]==list(range(40))
    lists["confirmation"]=groups
    studies["confirmation"]=confirmation(names,root)
    new_tests(root,lists,studies)
    human=natural_summary(root,read(root/"review/human.json")["models"])
    assert all("ten" in item["tests"] and "stress" in item["tests"] for item in human.values())
    render(studies,HERE/"four.html",human)
    script(read(Q/"transfer.json"),HERE/"speaker.html")
    if args.listen:
        for split,data in studies.items():
            listening(lists[split],data,split)
        render(studies,HERE/"build/listen.html",human)


if __name__=="__main__":
    main()

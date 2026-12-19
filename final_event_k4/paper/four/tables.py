"""Regenerate the manuscript tables from option-level replay estimates and the first study."""
from pathlib import Path
import json
import hashlib
import math
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
BUILD = HERE/"build"
RESEARCH = HERE.parents[1]/"four_query"
sys.path.insert(0,str(HERE.parent/"submission"))
import evidence as base
import natural_numbers

base.BUILD = BUILD
fmt = base.fmt
row = base.row


def earlier():
    BUILD.mkdir(exist_ok=True)
    base.case()
    base.main_tables()
    base.check_bounds()
    base.audit_primary()
    base.supplemental_tables()
    base.output("evidence_numbers",[
        r"\expandafter\def\csname stat/new/%s\endcsname{%s}"%(k,base.numbers[k]) for k in sorted(base.numbers)])


def bracket(t,sign=True,decimals=2):
    return "$[%s, %s]$"%tuple(fmt(x,decimals,sign) for x in t[1:])


def change(t):
    return "$%s$ %s"%(fmt(t[0],2,True),bracket(t))


def forest(study):
    keys = ("cue_vs_earlier","vs_current","vs_prior","coverage","duration","vs_full")
    estimates = [[study["models"][m]["fresh"]["all"]["crossed"][k] for m in base.MODELS] for k in keys]
    lo = min(-5,min(v[1] for r in estimates for v in r))
    hi = max(5,max(v[2] for r in estimates for v in r))
    for gap in (2,5,10,15,20,25,30,40,50,60,80,100):
        first = gap*math.floor(lo/gap)
        last = gap*math.ceil(hi/gap)
        if (last-first)/gap<=5:
            break
    scale = lambda value: "%.3f"%(96+136*(value-first)/(last-first))
    rows = []
    for k in range(first,last+1,gap):
        x = scale(k)
        colour = "graytext" if k==0 else "gridcolor"
        rows.append(r"\draw[%s] (%s,9)--(%s,117);"%(colour,x,x))
        rows.append(r"\node at (%s,2) {$%+d$};"%(x,k) if k else r"\node at (%s,2) {$0$};"%x)
    for y,measures in zip(range(108,0,-18),estimates,strict=True):
        for i,(v,l,h) in enumerate(measures):
            assert first <= l <= v <= h <= last
            color = ["teal","orange"][i]
            r = y+3-6*i
            rows.append(r"\draw[%s,line width=1pt] (%s,%d)--(%s,%d);"%(color,scale(l),r,scale(h),r))
            mark = r"circle (2.2pt)" if not i else r"++(-2,-2) rectangle ++(4,4)"
            rows.append(r"\fill[%s] (%s,%d) %s;"%(color,scale(v),r,mark))
    base.output("four_contrasts",rows)


def poster_rows(study):
    rows = []
    titles = ("Qwen2-Audio","MiDashengLM")
    for i,m in enumerate(base.MODELS):
        rows.append(r"\begin{scope}[shift={(%d,0)}]"%(255*i))
        def node(x,y,value,align="west",color="navy",style=r"\bfseries\normalsize"):
            rows.append(r"\node[font=\sffamily%s,anchor=%s,text=%s] at (%d,%d) {%s};"%
                        (style,align,color,x,y,value))
        node(119,126,titles[i],"center",style=r"\bfseries\large")
        for j,name in enumerate(("Original question","New question")):
            height = 101-61*j
            node(0,height,name)
            for side,key,title,color in [(0,"matched_"+("M","P")[j],"Matched","orange"),
                                          (1,"P","Fixed","teal")]:
                y = height-18-18*side
                node(0,y,title,color=color,style=r"\small")
                rows.append(r"\fill[gridcolor!55!white] (62,%d) rectangle ++(134,10);"%(y-5))
                value,lo,hi = study["models"][m]["fresh"]["all"]["source"][key]
                assert 0 <= lo <= value <= hi <= 100
                a,b = 62+lo*1.34,62+hi*1.34
                rows.append(r"\fill[%s] (62,%d) rectangle ++(%.4f,10);"%(color,y-5,value*1.34))
                rows.append(r"\draw[navy,line width=.85pt] (%.4f,%d)--(%.4f,%d);"%(a,y,b,y))
                for x in (a,b):
                    rows.append(r"\draw[navy,line width=.85pt] (%.4f,%.1f)--(%.4f,%.1f);"%(x,y-2.7,x,y+2.7))
                node(239,y,fmt(value,1)+r"\%","east",color)
        rows.append(r"\end{scope}")
    base.output("board_rows",rows)


def same_case():
    """Revisit the earlier paper's two recordings in the same order and layout."""
    path = RESEARCH/"evidence/qwen-familiar.npz"
    info = base.data(path.with_suffix(".json"))
    assert info["seeds"][0]==17 and info["waves"][0]==base.data(base.PAPER/"envelopes.json")["groups"][0]["signals"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert info["scores"]==digest
    base.inputs[str(path.relative_to(RESEARCH.parent))] = digest
    lines = []
    with np.load(path,allow_pickle=False) as data:
        matched = data["matched"][0,0,:2,:2,2,0]
        assert (matched[...,0]>=matched[...,1]).tolist()==[[True,False],[True,False]]
        earlier = data["full"][0,0,:2,2,0]
        assert (earlier[:,0]>=earlier[:,1]).tolist()==[True,False]
        fresh = data["fixed"][0,0,:2,2,0]
    for x,(a,b),gold in zip((181,219),fresh,(True,False),strict=True):
        yes = a>=b
        fill,ink = ("pale","teal") if yes==gold else ("peach","orange")
        lines.append(r"\fill[%s,rounded corners=2pt] (%d,-11.5) rectangle (%d,-.5);"%(fill,x-14,x+14))
        lines.append(r"\node[text=%s,font=\figtext\bfseries] at (%d,-6) {%s};"%(ink,x,"Yes" if yes else "No"))
    base.output("case_fixed",lines)


def additional():
    width = base.data(RESEARCH/"width.json")
    lost = base.data(RESEARCH/"transfer.json")
    field = base.data(RESEARCH/"human.json")
    audit = base.data(RESEARCH/"prediction_check.json")
    assert audit["post_hoc"] and audit["resamples"]==20000
    merge = base.data(RESEARCH/"merging.json")
    assert lost["draws"]==width["draws"]==merge["draws"]==field["resampling"]["n"]==20000
    assert lost["joint"] and lost["joint_crossed"] and lost["mechanism"] and lost["mechanism_crossed"]
    for mode in ("groups","crossed"):
        for m in base.MODELS:
            verdict = field["models"][m]["decisions"][mode]["full_width"]
            assert verdict["passed"] == (m=="dasheng")
            assert field["models"][m]["decisions"][mode]["quarter"]["passed"] == (m=="dasheng")
            assert (verdict["lower"]["old"]>=-5)==(m=="dasheng")
    d = lost["sources"]
    numbers = {"transfer/groups":d["groups"],"transfer/n":d["n"],"transfer/names":len(d["labels"])}
    changed,real,bench = [],[],[]
    for m,label in base.MODELS.items():
        q = lost["models"][m]
        x = q["estimates"]["source"]
        people = field["models"][m]
        y,z = people["summary"],people["contrasts"]
        def put(name,v):
            assert m+"/"+name not in numbers
            numbers[m+"/"+name] = v
        for mode,suffix in (("source","transfer"),("crossed","retake")):
            for k,vals in q["estimates"][mode].items():
                signed = k.startswith(("delta_","vs_")) or k.endswith("_only") or "_minus_" in k
                put(suffix+"/"+k,fmt(vals[0],2,signed))
                put(suffix+"/"+k+"/ci",bracket(vals,signed))
                put(suffix+"/"+k+"/lower",fmt(vals[1],2,signed))
        put("people/long",base.rate(base.result(m,"field_results"),"selective"))
        put("people/answers",base.rate(base.result(m,"reply_results")["conditions"]["primary"],"adaptive","any"))
        for mode in ("source","crossed"):
            delta = q["frame_retention_diagnostic"][mode]
            put("transfer/fixed/"+mode,fmt(delta[0],2,True))
            put("transfer/fixed/"+mode+"/ci",bracket(delta))
            put("transfer/fixed/"+mode+"/lower",fmt(delta[1],2,True))
        post = audit["models"][m]
        for condition in ("agree", "oppose"):
            scores = post["first"][condition]
            assert scores["comparisons"] == 4*scores["grids"] == 24576
            assert abs(100*scores["identical"]/scores["comparisons"]-scores["agreement"]["mean"]) < 1.e-9
            for key in ("original", "agreement", "swapped"):
                put(condition+"/"+key,fmt(scores[key]["mean"]))
        for key in ("both_orders","ranking"):
            s = post["transfer"][key]
            put("check/"+key,fmt(s["mean"],2,True))
            put("check/"+key+"/ci",bracket([s["mean"],*s["crossed"]]))
        track = q["pair_changes"]["original"]
        assert abs(100*(track["gained"]-track["lost"])/track["total"]-x["delta_M"][0])<1.e-9
        put("transfer/kept",format(track["kept"],","))
        put("transfer/pre",format(track["kept"]+track["lost"],","))
        put("transfer/retained",fmt(100*track["kept"]/(track["kept"]+track["lost"])))
        put("transfer/equal",fmt(q["names"]["P"]["average"]))
        put("transfer/without",fmt(q["without_pilot"]["source"]["P"][0]))
        for name,r in width["models"][m].items():
            a = r["estimates"]["source"]
            for key in ("P","frame_P","keys_P","values_P","vs_frame"):
                if key in a:
                    put("width/"+name+"/"+key,fmt(a[key][0],2,key=="vs_frame"))
        for k,v in width["ingestion"][m]["quartiles"].items():
            put("ingest/"+k,fmt(v[1]))
        for key,metrics in y.items():
            put("people/"+key,fmt(metrics["redirect_pair"]["mean"]))
        for key,v in z.items():
            for metric in ("match_pair","redirect_pair"):
                u = v[metric]
                put("people/"+key+"/"+metric,fmt(u["mean"],2,True))
                put("people/"+key+"/"+metric+"/lower",fmt(u["groups"][0],2,True))
                put("people/"+key+"/"+metric+"/crossed",bracket([u["mean"],*u["crossed"]]))
        def diff(metric):
            v = z["full_width-matched"][metric]
            return change([v["mean"],*v["groups"]])
        changed.append(row(label,*(fmt(x[k][0]) for k in ("matched_M","matched_P","original_P","frame_P","keys_P","values_P")),
                           r"\textbf{%s}"%fmt(x["P"][0]),fmt(x["single"][0]),
                           change(x["delta_M"]),change(x["delta_P"])))
        real.append(row(label,fmt(y["matched"]["match_pair"]["mean"]),
                        *(fmt(y[k]["redirect_pair"]["mean"]) for k in ("matched","native","text","swap_full_width","quarter")),
                        r"\textbf{%s}"%fmt(y["full_width"]["redirect_pair"]["mean"]),
                        fmt(y["full_width"]["redirect"]["mean"]),diff("match_pair"),diff("redirect_pair")))
        for split,cohort in (("fresh","Familiar"),("transfer","Withheld")):
            b = merge["models"][m][split]
            a = b["estimates"]["source"]
            for k in ("mean","local","global"):
                put("benchmark/"+split+"/"+k,fmt(a[k+"_P"][0]))
            put("benchmark/"+split+"/changed",format(b["changed"],","))
            put("benchmark/"+split+"/trained",fmt(a["P"][0]))
            bench.append(row(label,cohort,*(fmt(a[k+s+"_P"][0]) for s in ("_dense","")
                                             for k in ("mean","local","global")),fmt(a["P"][0])))
    base.output("transfer_rows",changed)
    base.output("human_rows",real)
    base.output("benchmark_rows",bench)
    numbers.update(natural_numbers.render(base,RESEARCH,change,bracket))
    return numbers


def outcomes():
    source = RESEARCH/"results.json"
    study = base.data(source)
    assert study["resampling"]["draws"]==20000
    assert study["joint"] and study["joint_crossed"]
    same_case()
    forest(study)
    poster_rows(study)
    d = study["sources"]
    numbers = dict(groups=d["groups"],clips=d["n"],names=len(d["labels"]),strict=d["strict"])
    numbers.update(additional())
    front,ablations = [],[]
    for m,label in base.MODELS.items():
        data = study["models"][m]
        fresh = data["fresh"]
        full = fresh["all"]
        x = full["source"]
        c = full["crossed"]
        choices = data["development"]["selected"]
        assert choices["name"]=="varied" and choices["epoch"]==2
        timing = data["timing"]
        def put(key,value):
            assert m+"/"+key not in numbers
            numbers[m+"/"+key] = value
        put("epoch",choices["epoch"])
        put("selected",fmt(choices["rate"]*100))
        put("dev",fmt(data["dev"]["all"]["source"]["P"][0]))
        put("seedmin",fmt(min(full["by_seed"]["P"])))
        put("seedmax",fmt(max(full["by_seed"]["P"])))
        put("isolated",fresh["isolated"]["changed"])
        put("isolated_n",fresh["isolated"]["n"])
        put("pilot",fmt(fresh["isolated"]["single_call"]["P"]))
        put("meanclass",fmt(fresh["names"]["P"]["average"]))
        tracked = fresh["pair_changes"]["original"]
        for field in ("gained","lost","kept","total"):
            put("tracked/"+field,format(tracked[field],","))
        put("tracked/retained",fmt(100*tracked["kept"]/(tracked["kept"]+tracked["lost"])))
        assert abs(100*(tracked["gained"]-tracked["lost"])/tracked["total"]-x["delta_M"][0])<1.e-9
        for part in ("fresh","dev","familiar","unseen"):
            table = data[part]["all"]["source"]
            for key,val in table.items():
                signed = key.startswith(("delta_","vs_","cue_vs_")) or key in ("duration","coverage")
                put(part+"/"+key,fmt(val[0],2,signed))
                put(part+"/"+key+"/ci",bracket(val,signed))
                put(part+"/"+key+"/lower",fmt(val[1],2,signed))
        for key,stat in c.items():
            signed = key.startswith(("delta_","vs_","cue_vs_")) or key in ("duration","coverage")
            put("crossed/"+key,fmt(stat[0],2,signed))
            put("crossed/"+key+"/lower",fmt(stat[1],2,signed))
            put("crossed/"+key+"/ci",bracket(stat,signed))
        for k in ("strict","without_pilot"):
            for key in ("P","delta_M","delta_P"):
                v = fresh[k]["source"][key]
                put(k+"/"+key,fmt(v[0],2,key!="P"))
                put(k+"/"+key+"/ci",bracket(v,key!="P"))
        for arm,stats in timing["read_ms"].items():
            put("time/"+arm,fmt(stats[1]))
        put("time/write",fmt(timing["cpu_write_ms"][1]))
        front.append(row(label,*(fmt(x[k][0]) for k in ["matched_M","matched_P","old4_P","full_P","earlier_P","current_P"]),
                         r"\textbf{%s}"%fmt(x["P"][0]),fmt(x["single"][0]),change(x["delta_M"]),change(x["delta_P"])))
    for label,key in [
            ("Fixed, cropped expansion", "P"), ("Fixed, no pilot seed","without_pilot"), ("Fixed, stricter uploader set","strict"),
            ("Uncompressed audio, direct","original_P"),("Earlier short read (128 or 8)","short_P"),
            ("Earlier blind writer","blind_original_P"),("Repeated training data","repeat_P"),
            ("Additional full-length sources","wider"),
            ("Retrained temporal prior","prior_P"), ("Current cue","current_P"),
            ("Earlier cue, same reader text","earlier_P"), ("Training centroids","centroid_P"),
            ("Expanded centroids","centroid_expanded_P")]:
        values = []
        for m in base.MODELS:
            fresh = study["models"][m]["fresh"]
            item = fresh[key]["source"]["P"] if key in ("without_pilot","strict") else fresh["all"]["source"][key]
            values.extend([fmt(item[0]),bracket(item,False)])
        ablations.append(row(label,*values))
    base.output("four_rows",front)
    base.output("ablation_rows",ablations)
    base.output("four_numbers",[r"\expandafter\def\csname stat/four/%s\endcsname{%s}"%(k,val)
                                for k,val in sorted(numbers.items())])
    print("Four-position entries",len(numbers),"groups",d["groups"])


if __name__=="__main__":
    assert __debug__
    earlier()
    outcomes()
    (BUILD/"sources.json").write_text(json.dumps(base.inputs,sort_keys=True,indent=2)+"\n")

"""Generate the fit, cue, exposure and natural-audio tables from the score replays."""
import hashlib
import math
from pathlib import Path
import numpy as np

EARLY=("matched","equal","selected","cued","tuned")
WRITERS=dict(matched="Matched",equal=r"Matched$+$",selected=r"Matched$^\star$",
             cued="Cued",tuned=r"Cued$^\star$",fixed="Fixed")
SHORT={"qwen":"Qwen","dasheng":"MiDasheng"}


def poster(base,study):
    """Same training exposure, four inputs, fixed reader question. Show both cue assignments."""
    rows=[]
    for i,m in enumerate(base.MODELS):
        rows.append(r"\begin{scope}[shift={(%d,0)}]"%(291*i))
        def label(x,y,value,anchor="west",color="navy",style=r"\bfseries\normalsize"):
            rows.append(r"\node[font=\sffamily%s,anchor=%s,text=%s] at (%d,%d) {%s};"%
                        (style,anchor,color,x,y,value))
        label(137,136,("Qwen2-Audio","MiDashengLM")[i],"center",style=r"\bfseries\large")
        for x,v in ((0,"Writer"),(62,"Cue"),(229,"Both correct")):
            label(x,115,v,"center" if x>200 else "west","graytext",r"\bfseries\small")
        for y in (106,64,22):
            rows.append(r"\draw[gridcolor,line width=.45pt] (0,%d)--(273,%d);"%(y,y))
        for j,(key,title) in enumerate((("equal","Matched+"),("cued","Cued"),("fixed","Fixed"))):
            top=94-42*j
            label(0,top-(0 if j==2 else 9),title,color="teal" if j==2 else "navy")
            hist=study[m]["all"][key]
            for k,(metric,cue,color) in enumerate([("P","None","teal")] if j==2 else
                                 [("M","Current","navy"),("P","Earlier","orange")]):
                y=top-18*k
                label(62,y,cue,color=color,style=r"\small")
                rows.append(r"\fill[gridcolor!40!white] (105,%d) rectangle ++(127,10);"%(y-5))
                val=hist[metric]
                mean=val["mean"]
                a,b=val["crossed"]
                assert 0<=a<=mean<=b<=100
                rows.append(r"\fill[%s] (105,%d) rectangle ++(%.4f,10);"%(color,y-5,mean*1.27))
                for style,lw in (("white",1.9),("ink",.75)):
                    r=105+a*1.27
                    s=105+b*1.27
                    lines=r"(%.4f,%d)--(%.4f,%d)"%(r,y,s,y)
                    for z in (r,s):
                        lines+=r" (%.4f,%.1f)--(%.4f,%.1f)"%(z,y-2.75,z,y+2.75)
                    rows.append(r"\draw[%s,line width=%.2fpt] %s;"%(style,lw,lines))
                label(273,y,base.fmt(mean,1)+r"\%","east",color)
        rows.append(r"\end{scope}")
    base.output("review_board",rows)


def forest(base,study):
    """Full-sample contributions in points. Signed endpoints share a common scale."""
    keys=("gain","gain_E","gain_B","gain_I","outside","vs_oracle")
    v=[[study[m]["all"]["cued"][key] for m in base.MODELS] for key in keys]
    bounds=[u["crossed"] for pair in v for u in pair]
    l=min(-2,min(a for a,b in bounds))
    h=max(5,max(b for a,b in bounds))
    for d in (2,5,10,15,20,25,30,40):
        lo=d*math.floor(l/d)
        hi=d*math.ceil(h/d)
        if hi-lo<=5*d:
            break
    def x(p):
        return "%.3f"%(81+149*(p-lo)/(hi-lo))
    lines=[]
    for i in range(lo,hi+1,d):
        lines.append(r"\draw[%s] (%s,9)--(%s,117);" % ("graytext" if i==0 else "gridcolor",x(i),x(i)))
        lines.append(r"\node at (%s,2) {$%s$};" % (x(i),f"{i:+d}" if i else "0"))
    for j,pair in enumerate(v):
        for k,item in enumerate(pair):
            left,right=item["crossed"]
            center=x(item["mean"])
            y=108-j*18+(2.5 if k==0 else -2.5)
            style="teal" if k==0 else "orange"
            lines.append(r"\draw[%s,line width=1pt] (%s,%.1f)--(%s,%.1f);"%(style,x(left),y,x(right),y))
            if k==0:
                lines.append(r"\fill[teal] (%s,%.1f) circle (1.95pt);"%(center,y))
            else:
                lines.append(r"\fill[orange] (%s,%.1f) ++(-1.8,-1.8) rectangle ++(3.6,3.6);"%(center,y))
    base.output("review_forest",lines)


def development(base,budget):
    """Plot all eight development choices of all three writers."""
    specs=[("matched","navy","circle"),("current","orange","square"),("blind","teal","triangle")]
    seq=[(c,e) for c in ("wider","varied") for e in (1,2,4,6)]
    y_all=[x["M"] for m in base.MODELS for role,_,_ in specs
           for x in budget[m]["selection"][role]["candidates"]]
    lo=5*math.floor((min(y_all)-1)/5)
    hi=5*math.ceil((max(y_all)+1)/5)
    step=5 if hi-lo<=30 else 10
    lines=[]
    for j,m in enumerate(base.MODELS):
        panel=budget[m]["selection"]
        def xx(i):
            return 24+239*j+23*i+(15 if i>=4 else 0)
        def yy(v):
            return 23+80*(v-lo)/(hi-lo)
        lines.append(r"\node[font=\sffamily\bfseries\footnotesize] at (%d,115) {%s};"%(xx(0)+88,"Qwen2-Audio" if not j else "MiDashengLM"))
        for i,key in enumerate(("Full duration","Cropped")):
            start=xx(4*i)
            end=xx(4*i+3)
            lines.append(r"\fill[%s] (%d,23) rectangle (%d,103);"%("gridcolor!13" if not i else "pale!57",start-7,end+7))
            for k in range(lo,hi+1,step):
                y=yy(k)
                lines.append(r"\draw[gridcolor] (%d,%.3f)--(%d,%.3f);"%(start-7,y,end+7,y))
                if not i:
                    lines.append(r"\node[anchor=east] at (%d,%.3f) {%d};"%(start-7,y,k))
            for pos,ep in enumerate((1,2,4,6)):
                lines.append(r"\node at (%d,15) {%d};"%(xx(pos+4*i),ep))
            lines.append(r"\node at (%.1f,4) {%s};"%((start+end)/2,key))
        for r,(role,color,shape) in enumerate(specs):
            option=panel[role]
            chosen=tuple(option["selected"])
            values=option["candidates"]
            assert [(c["corpus"],c["epoch"]) for c in values]==seq
            coords=["(%.2f,%.3f)"%(xx(i)+(r-1)*3.25,yy(v["M"])) for i,v in enumerate(values)]
            for segment in (coords[:4],coords[4:]):
                lines.append(r"\draw[%s,line width=.65pt] %s;"%(color,"--".join(segment)))
            for i,point in enumerate(coords):
                if chosen==seq[i]:
                    lines.append(r"\draw[%s,line width=.65pt] %s circle (3.45pt);"%(color,point))
                if shape=="circle":
                    mark="circle (1.8pt)"
                elif shape=="square":
                    mark="++(-1.7,-1.7) rectangle ++(3.4,3.4)"
                else:
                    mark="++(0,2.35) -- ++(-2.3,-4) -- ++(4.6,0) -- cycle"
                lines.append(r"\fill[%s] %s %s;"%(color,point,mark))
    base.output("review_development",lines)


def ten_trajectories(research,m):
    """Trace each lineage from training to the stored, balanced-question evaluation."""
    from review_human import score
    import json
    def read(path):
        return json.loads(path.read_text())
    root=research/"evidence/review"
    rows=read(research/"evidence/natural/sources.json")["recordings"]
    study=read(root/"human.json")
    ids=study["lab"]
    raw=root/f"{m}-original.npz"
    origin=study["models"][m]
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==origin["original_hash"]
    with np.load(raw,allow_pickle=False) as f:
        rates={k:(score(rows,k,f[k])["M"].mean(0)*100).round(10) for k in ("wide","lab")}
    for k,v in rates.items():
        assert abs(v.mean()-origin["ten"]["standard"]["summary"][k]["M"]["mean"])<1.e-9
    result=[]
    for j,seed in enumerate(ids):
        meta=read(root/m/f"wide-{seed}.json")
        adapted=read(root/m/f"lab-{seed}.json")
        assert meta["scores"]==adapted["wide"]
        assert meta["epoch"]==2 and meta["trace"]["records"][2]["epoch"]==2
        result.append(dict(seed=seed,train=meta["trace"]["records"][2]["train"],
                           dev=meta["development"]["redirect_pair"],
                           wide=float(rates["wide"][j]),lab=float(rates["lab"][j])))
    return result


def estimates(base,values):
    from review_region import interval
    fmt=base.fmt
    row=base.row
    study,ledger,natural,extra,legacy,law,parents,stress,fits,stability,replay=values
    budget=ledger["models"]
    assert study["draws"]==20000 and natural["draws"]==extra["draws"]==100000
    assert study["protocol"]==ledger["protocol"]==extra["protocol"]==natural["protocol"]
    assert len(parents["groups"])==40 and len(stress["recordings"])==20
    macros=dict(groups=40,names=len(parents["labels"]),overlap=parents["earlier_uploaders"])
    control={key:[] for key in ("discovery","confirmation")}
    costs=[]
    comparison=[]
    diagnostic=[]
    replicate=[]
    human_extended=[]
    robust=[]
    def ci(c,mode="crossed",digits=2):
        return "$[%s, %s]$"%tuple(fmt(t,digits,True) for t in c[mode])
    def change(c,mode="crossed",digits=2):
        return "$%s$ %s"%(fmt(c["mean"],digits,True),ci(c,mode,digits))
    def signed(c):
        return "$%s$"%fmt(c["mean"],2,True)
    def put(name,value):
        assert name not in macros
        macros[name]=value
    def number(name,c,signed=True,mode="crossed"):
        put(name,fmt(c["mean"],2,signed))
        put(name+"/ci",ci(c,mode))
        put(name+"/lower",fmt(c[mode][0],2,signed))
        put(name+"/upper",fmt(c[mode][1],2,signed))
    flagged,=[r for r in fits if r["train"]<=50]
    other=[r["lab"] for r in fits if r["train"]>50]
    assert len(other)==9 and flagged["seed"]==2015
    put("failure/seed",flagged["seed"])
    for k in ("train","dev","wide","lab"):
        put("failure/"+k,fmt(flagged[k]))
    put("failure/lower",fmt(min(other)))
    put("failure/upper",fmt(max(other)))
    thirty=stability["samples"]["thirty"]
    timely=thirty["timing"]
    assert timely["reference"]["flags"]==[] and timely["wide"]["flags"]==[4124]
    put("thirty/flag",timely["wide"]["flags"][0])
    put("thirty/upper",fmt(timely["wide"]["upper95"]*100))
    put("thirty/attempts",fmt(timely["wide"]["attempts"],3))
    for split in ("original","stress"):
        a=thirty[split]
        for k,z in a["contrasts"]["original"].items():
            number(f"thirty/{split}/{k}",z,True,"independent")
        where=[i for i,r in enumerate(thirty["training"]["wide"]) if r["flag"]]
        j,=where
        put(f"thirty/{split}/flag/lab",fmt(a["per_fit"]["lab"][j]))
        put(f"thirty/{split}/flag/wide",fmt(a["per_fit"]["wide"][j]))
        put(f"thirty/{split}/flag/train",fmt(thirty["training"]["wide"][j]["train"]))
    for m,d in replay["models"].items():
        assert all(d["same_decisions"].values())
        put(f"{m}/flips",sum(v["changed"] for v in d["decisions"].values()))
        put(f"{m}/reread",fmt(d["alternative"]["contrasts"]["original"]["independent"][0],2,True))
    from review_report import reader_differences
    difference=reader_differences(study["splits"]["confirmation"])
    number("reader/gain_I",difference["gain_I"],True,"independent")
    for m in base.MODELS:
        model=SHORT[m]
        for cohort,tag in (("discovery","old"),("confirmation","new")):
            z=study["splits"][cohort]["models"][m]
            assert z["groups"]==(80 if tag=="old" else 40)
            main=z["all"]
            if control[cohort]:
                control[cohort].append(r"\midrule")
            for method in (*EARLY,"fixed"):
                c=main[method]
                stub=m+"/"+tag+"/"+method+"/"
                lo,hi=interval(*(c[k]["mean"] for k in ("M","P","S")),100)
                assert lo<=0 and lo-1.e-8<=c["gain_I"]["mean"]<=hi+1.e-8
                put(stub+"region","$[%s, %s]$"%(fmt(lo,2,True),fmt(hi,2,True)))
                for k,stat in c.items():
                    number(stub+k,stat,k not in ("M","P","repeat","repeat_reverse_layout","single","oracle","rate_I","rate_B","rate_E","won_I","lost_I","won_oracle","lost_oracle"))
                    if "independent" in stat:
                        number(stub+k+"/ind",stat,True,"independent")
                for k in ("M","P","gain","outside","gain_I"):
                    number(stub+"nonpilot/"+k,z["nonpilot"][method][k],k not in ("M","P"))
                if method in ("equal","selected"):
                    intersection=-100*c["fixed_minus_M"]["mean"]/c["gain"]["mean"]
                    put(stub+"intersection",fmt(intersection))
                if method!="fixed":
                    control[cohort].append(row(model if method=="matched" else "",WRITERS[method],
                        fmt(c["M"]["mean"]),fmt(c["P"]["mean"]),signed(c["S"]),fmt(c["repeat"]["mean"]),
                        change(c["gain"]),change(c["fixed_minus_M"]),change(c["fixed_minus_P"])))
                if method in ("matched","equal","selected","cued","tuned"):
                    name=model if method=="matched" else ""
                    if method=="matched" and diagnostic:
                        diagnostic.append(r"\midrule")
                    diagnostic.append(row((name+(" 80" if tag=="old" else " 40")) if name else "",
                        WRITERS[method],*[fmt(c["rate_"+k]["mean"],1) for k in "EBI"],
                        *[signed(c["gain_"+k]) for k in "EBI"],change(c["outside"]),ci(c["gain_I"])))
        recipe=budget[m]["recipes"]
        if costs:
            costs.append(r"\midrule")
        for k in ("matched","equal","selected","cued","tuned","fixed"):
            v=recipe[k]
            desc={"original":"Original","varied":"Crop","wider":"Full"}[v["corpus"]]
            put(m+"/"+k+"/corpus",desc)
            put(m+"/"+k+"/epochs",v["epoch"])
            put(m+"/"+k+"/cost",fmt(v["median_seconds"]/60,1))
            choice=budget[m]["selection"][{"fixed":"blind","cued":"current","tuned":"current"}.get(k,"matched")]
            rate="--"
            if k!="matched":
                x,=[r["M"] for r in choice["candidates"] if (r["epoch"],r["corpus"])==(v["epoch"],v["corpus"])]
                rate=fmt(x)
                put(m+"/"+k+"/dev",rate)
            costs.append(row(model if k=="matched" else "",WRITERS[k],desc,str(v["epoch"]),f"{v['updates']:,}",
                f"{v['exposures']:,}",str(v["batch"]),str(v["own_pilot_options"]),rate,fmt(v["median_seconds"]/60,1)))
        prior=legacy["models"][m]["evaluation"]["full"]
        data=natural["models"][m]
        for k in ("paired","independent"):
            put(m+"/law/"+k,fmt(law[m][k][0],3,True))
        put(m+"/law/count",law[m]["passing"])
        for split in ("six","ten","sixteen","stress"):
            d=data[split]["standard"]
            stub=m+"/"+split+"/"
            assert d["fits"]=={"six":6,"ten":10,"sixteen":16,"stress":10}[split]
            for k,v in d["summary"].items():
                for metric,r in v.items():
                    number(stub+k+"/"+metric,r,False,"independent")
            for field,r in d["contrasts"].items():
                number(stub+field,r,True,"independent")
            def rate(k,metric="P"):
                return fmt(d["summary"][k][metric]["mean"])
            if split in ("six","ten"):
                old=split=="six"
                if old:
                    delta=change(prior["contrasts"]["labels-matched"]["match_pair"])
                    raw=change(prior["contrasts"]["labels-native"]["redirect_pair"])
                    teacher=fmt(prior["summary"]["difference"]["redirect_pair"]["mean"])
                    assert abs(prior["summary"]["labels"]["redirect_pair"]["mean"]-d["summary"]["lab"]["P"]["mean"])<1.e-8
                else:
                    delta=change(d["contrasts"]["original"],"independent")
                    raw=change(d["contrasts"]["raw"],"independent")
                    teacher="--"
                if m=="dasheng" and old:
                    comparison.append(r"\midrule")
                comparison.append(row(model if old else "","6" if old else "10",rate("matched","M"),rate("matched"),
                    rate("native"),rate("text"),rate("wide"),teacher,rate("lab"),delta,raw))
            name={"six":"6","ten":"10","sixteen":"16","stress":r"10$^\dagger$"}[split]
            if m=="dasheng" and split=="six":
                replicate.append(r"\midrule")
            replicate.append(row(model if split=="six" else "",name,rate("lab"),rate("matched","M"),rate("matched"),
                change(d["contrasts"]["original"],"independent"),change(d["contrasts"]["new"],"independent"),
                change(d["contrasts"]["adapt"],"independent"),change(d["contrasts"]["raw"],"independent")))
            if split=="ten":
                robust.append(row(model,*[change(data[split][kind]["contrasts"]["original"],"independent")
                        for kind in ("standard","both_layouts","novel_stems","intact")]))
            for u in ("both_layouts","intact","novel_stems","unanimous"):
                if u in data[split]:
                    number(stub+u,data[split][u]["contrasts"]["original"],True,"independent")
            if split!="stress":
                for k in ("original","new"):
                    c=d["contrasts"][k]
                    put(stub+k+"/exchange",ci(c,"exchanges"))
        if m=="qwen":
            for split,tag in (("original","30"),("stress",r"30$^\dagger$")):
                z=thirty[split]["standard"]
                assert z["fits"]==30 and z["groups"]==(50 if split=="original" else 10)
                replicate.append(row("",tag,fmt(z["summary"]["lab"]["M"]["mean"]),
                    fmt(z["summary"]["matched"]["M"]["mean"]),fmt(z["summary"]["matched"]["P"]["mean"]),
                    *[change(z["contrasts"][a],"independent") for a in ("original","new","adapt","raw")]))
        for split in ("original","stress"):
            for k in ("equal","selected"):
                est=data["expanded"][split][k]
                stub=f"{m}/{split}/{k}/"
                for key,v in est.items():
                    if key!="precision":
                        number(stub+key,v,key not in ("M","P"),"independent")
                if split=="original":
                    c=extra["models"][m][k]
                    for f in ("S","gain_I","outside","vs_oracle"):
                        number(stub+f,c[f],True,"independent")
                    assert abs(c["gain"]["mean"]-est["cue_gain"]["mean"])<1.e-8
                human_extended.append(row(model if k=="equal" else "",("100" if split=="original" else "20") if k=="equal" else "",
                    WRITERS[k],fmt(est["M"]["mean"]),fmt(est["P"]["mean"]),change(est["cue_gain"],"independent"),
                    change(est["Lab_minus_M"],"independent"),
                    change(c["gain_I"],"independent") if split=="original" else "--"))
    for k,lines in control.items():
        base.output("review_"+k,lines)
    for tag,data in (("natural",comparison),("sensitivity",replicate),("extend",human_extended),
                     ("strict",robust),("budgets",costs),("terms",diagnostic)):
        base.output("review_"+tag,data)
    poster(base,study["splits"]["confirmation"]["models"])
    forest(base,study["splits"]["confirmation"]["models"])
    development(base,budget)
    base.output("review_numbers",[r"\expandafter\def\csname stat/review/%s\endcsname{%s}"%(key,entry)
                                  for key,entry in sorted(macros.items())])
    return len(macros)


def render(base,research):
    folder=research/"evidence/review"
    def read(name):
        return base.data(folder/f"{name}.json")
    study,budget,human,extra=[read(k) for k in ("controlled","budget","human","natural_cues")]
    legacy=base.data(research/"evidence/natural/results.json")
    example=read("witness")
    assert example["group_index"]==10 and example["counts"]=={"qwen":8,"dasheng":10}
    assert example["candidates"]==640 and example["examples_per_reader"]==12
    law={m:read(m+"-six-law") for m in base.MODELS}
    for kind in ("controlled","natural"):
        locked=read("lock-"+kind)
        for sources in [locked["sources"],*locked["models"].values()]:
            for key,want in sources.items():
                assert hashlib.sha256((research.parents[1]/key).read_bytes()).hexdigest()==want,key
        assert locked["protocol"]==study["protocol"]
    assert budget["lock"]==hashlib.sha256((folder/"lock-controlled.json").read_bytes()).hexdigest()
    for m in base.MODELS:
        for split in ("discovery","confirmation","original","stress"):
            stamp=hashlib.sha256((folder/f"{m}-{split}.npz").read_bytes()).hexdigest()
            proof=read(f"{m}-{split}")
            target=(study["splits"][split]["models"][m]["scores"] if split in ("discovery","confirmation")
                    else human["models"][m][split+"_hash"])
            assert stamp==target==proof["scores"]
        assert law[m]["prior"]==hashlib.sha256((research/"evidence/natural/results.json").read_bytes()).hexdigest()
    stability=read("stability/results")
    replay=read("retrieval")
    def digest(path):
        return hashlib.sha256((folder/path).read_bytes()).hexdigest()
    assert replay["primary"]==digest("human.json")
    assert stability["lock"]==digest("stability/lock.json")
    assert read("stability/lock")["design"]==digest("stability/design.json")
    assert read("stability/design")["design"]==stability["design"]
    assert stability["samples"]["ten"]["original"]["standard"]==human["models"]["qwen"]["ten"]["standard"]
    for split in ("original","stress"):
        meta=read("stability/"+split)
        assert meta["lock"]==stability["lock"]
        assert meta["scores"]==digest(f"stability/{split}.npz")==stability["samples"]["thirty"][split]["scores"]
    return estimates(base,(study,budget,human,extra,legacy,law,read("parents"),read("stress"),
                           ten_trajectories(research,"qwen"),stability,replay))

"""Rebuild the cue and mixed-training results from the inference lock."""
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

GRID=(0,1,2,4,8,12,16)
SEEDS=[23,41,53,67,79]


def arm(k):
    return f"early{k:02d}"


def fraction(k):
    return f"{100*k/16:g}"


def graph(models,sensitivity):
    """Linear axis for exposure. Hollow points were added during development."""
    a=[]
    for m,offset,title in (("qwen",0,"Qwen2-Audio"),("dasheng",233,"MiDashengLM")):
        c=models[m]["choice"]
        assert tuple(r["k"] for r in c["grid"])==GRID
        extra=sensitivity["models"][m]["choice"]
        assert extra["primary"]==c["selected"] and tuple(r["k"] for r in extra["extra"])==(5,6,7)
        rows=sorted(c["grid"]+extra["extra"],key=lambda r:r["k"])
        t=rows[0]["M"]-5
        x=lambda k: offset+19+k*12
        y=lambda v: 17+v*.81
        a.append(r"\node[font=\sffamily\bfseries\footnotesize] at (%d,109) {%s};"%(x(8),title))
        a.append(r"\fill[teal!8] (%d,%.3f) rectangle (%d,98);"%(x(0),y(t),x(16)))
        for v in range(0,101,25):
            a.append(r"\draw[gridcolor,thin] (%d,%.3f)--(%d,%.3f);"%(x(0),y(v),x(16),y(v)))
            a.append(r"\node[anchor=east] at (%d,%.3f) {%d};"%(x(0)-3,y(v),v))
        a.append(r"\draw[teal,dashed,thin] (%d,%.3f)--(%d,%.3f);"%(x(0),y(t),x(16),y(t)))
        for k in (0,2,4,6,8,12,16):
            a.append(r"\node at (%d,6) {%s};"%(x(k),fraction(k)))
        for key,color in (("M","navy"),("P","orange")):
            route="--".join("(%d,%.3f)"%(x(r["k"]),y(r[key])) for r in rows)
            a.append(r"\draw[%s,line width=.72pt] %s;"%(color,route))
        for key,color in (("M","navy"),("P","orange")):
            for row in rows:
                k=row["k"]
                style=f"draw={color},fill="+(color if k in GRID else "white")+",line width=.72pt"
                px,py=x(k),y(row[key])
                if key=="M":
                    a.append(r"\draw[%s] (%d,%.3f) circle (2.1pt);"%(style,px,py))
                else:
                    a.append(r"\draw[%s] (%d,%.3f) rectangle ++(4,4);"%(style,px-2,py-2))
                if k==c["selected"]:
                    a.append(r"\draw[teal,line width=.85pt] (%d,%.3f) circle (4.3pt);"%(px,py))
    return a

def board(models,fmt):
    """Two aligned panels with levels and training/quartet intervals."""
    lines=[r"\path[use as bounding box] (0,0) rectangle (752,190);"]
    for m,start,title in (("qwen",0,"Qwen2-Audio"),("dasheng",386,"MiDashengLM")):
        x=models[m]["primary"]["levels"]
        k=models[m]["choice"]["selected"]
        def label(xpos,y,text,color="navy",strong=False,anchor="center",size=9):
            face=r"\heavy" if strong else r"\medium"
            lines.append(r"\node[anchor=%s,text=%s,font=\psize{%s}%s] at (%.2f,%.2f) {%s};"%
                          (anchor,color,size,face,xpos+start,y,text))
        def xs(j):
            return start+44+j*40+(11 if j==7 else 0)
        y=lambda v: 52+v*1.04
        label(1,181,title,strong=True,anchor="west",size=12)
        label(365,181,r"Chosen on development \enspace "+fraction(k)+r"\%","teal",True,"east",10)
        selected=xs(GRID.index(k))
        lines.append(r"\fill[pale,rounded corners=2pt] (%d,0) rectangle (%d,161);"%(selected-18,selected+18))
        for v in (0,25,50,75,100):
            label(21,y(v),v,"graytext",False,"east",8.5)
            lines.append(r"\draw[gridcolor,line width=.45pt] (%d,%.2f)--(%d,%.2f);"%(start+25,y(v),start+365,y(v)))
        lines.append(r"\draw[gridcolor,line width=.65pt] (%d,1)--(%d,161);"%(start+310,start+310))
        lines.append(r"\draw[gridcolor,line width=.45pt] (%d,31)--(%d,31);"%(start,start+365))
        for j,code in enumerate((*GRID,None)):
            selected=k==code
            label(xs(j)-start,41,fraction(code)+r"\%" if code is not None else "Fixed",
                  "teal" if selected else "navy",selected or code is None,size=9.5)
        for term,offset,color,desc,yt in (("M",-5,"navy","Orig.",21),("P",5,"orange","New",7)):
            label(0,yt,desc,color,True,"west",8.5)
            for j,code in enumerate((*GRID,None)):
                value=x["fixed" if code is None else arm(code)][term]
                lo,hi=(y(b) for b in value["paired"])
                mid=y(value["mean"])
                p=xs(j)+offset
                lines.append(r"\draw[%s,line width=.8pt] (%d,%.3f)--(%d,%.3f) (%d,%.3f)--(%d,%.3f) (%d,%.3f)--(%d,%.3f);"%
                             (color,p,lo,p,hi,p-2,lo,p+2,lo,p-2,hi,p+2,hi))
                if term=="M":
                    lines.append(r"\fill[navy] (%d,%.3f) circle (2.35pt);"%(p,mid))
                else:
                    lines.append(r"\fill[orange] (%.3f,%.3f) rectangle ++(4.6,4.6);"%(p-2.3,mid-2.3))
                label(xs(j)-start,yt,fmt(value["mean"],1),color,code==k,size=9.5)
    return lines


def numbers(base,study,natural,lock,law,sensitivity,blind):
    fmt=base.fmt
    macros={}
    def put(path,v):
        assert path not in macros
        macros[path]=str(v)
    def interval(limits,digits=2):
        return "$[%s, %s]$"%tuple(fmt(v,digits,True) for v in limits)
    def effect(z,method="paired",digits=2):
        return "$%s$ %s"%(fmt(z["mean"],digits,True),interval(z[method],digits))
    def define(key,z,signed=True,method="paired"):
        put(key,fmt(z["mean"],2,signed))
        if method in z:
            put(key+"/ci",interval(z[method]))
            put(key+"/lower",fmt(z[method][0],2,signed))
            put(key+"/upper",fmt(z[method][1],2,signed))
    cohort=lock["cohort"]
    assert cohort["parents"]==192 and cohort["groups"]==48 and cohort["names"]==24
    assert study["draws"]==20000 and natural["draws"]==100000
    assert tuple(base.MODELS)==("qwen","dasheng")
    models=study["models"]
    cues=[]
    for label,n in (("previous",40),("new",48)):
        if cues:
            cues.append(r"\midrule")
        for m,name in base.MODELS.items():
            row=study["previous"][m] if n==40 else models[m]["cued"]
            x=row["all"]
            b=row["bounds"]
            key=f"{m}/{n}/"
            for metric in ("M","P","D","q","won_I","lost_I","rate_E","rate_I","rate_B"):
                define(key+metric,x[metric],False)
            for metric in ("S","gain","outside","gain_I","gain_B","gain_E","certificate","vs_oracle"):
                define(key+metric,x[metric])
            for item in ("MPS","MPSD","MPSDq","by_target"):
                put(key+item,interval(b[item]))
            put(key+"omissions",sum(r["outside"]["paired"][0]<=0 for r in row["omit"].values()))
            put(key+"full_lower",fmt(law[label][m]["all"]["crossed"][0],2,True))
            define(key+"weighted",row["equal_name"]["outside"])
            define(key+"nonpilot",row["omit"]["17"]["outside"])
            if n==48:
                define(key+"first",row["first_block"]["outside"])
            cues.append(base.row(name,str(n),fmt(x["M"]["mean"]),fmt(x["P"]["mean"]),
                "$%s$"%fmt(x["S"]["mean"],2,True),
                *[effect(x[k]) for k in ("gain","outside","gain_I")],fmt(x["D"]["mean"]),interval(b["MPSD"])))
    base.output("mix_cues",cues)
    def grid_line(tag):
        r=[]
        for m in base.MODELS:
            a=models[m]
            x=a["primary"]
            selected=a["choice"]["selected"]
            emphasize=isinstance(tag,int) and tag==selected
            if tag=="contrast":
                z=x["contrasts"]["fixed_selected"]
                r.extend(["--","--",effect(z["M"],"independent"),effect(z["P"],"independent")])
                continue
            if tag in ("omit","blind"):
                extra=blind["models"][m]["primary"]
                assert extra["seeds"]==SEEDS and extra["groups"]==48
                assert extra["levels"]["zero"]["M"]==x["levels"][arm(0)]["M"]
                levels=extra["levels"][tag]
                assert levels["M"]==levels["P"]
                r.extend([fmt(levels[k]["mean"]) for k in ("M","P")])
                r.extend([effect(extra["contrasts"][tag][k]) for k in ("M","P")])
                continue
            role="fixed" if tag=="fixed" else arm(tag)
            z=x["levels"][role]
            levels=[fmt(z[k]["mean"]) for k in ("M","P")]
            r.extend([r"\textbf{%s}"%v for v in levels] if emphasize else levels)
            if tag==0:
                r.extend(["--","--"])
                continue
            if tag=="fixed":
                z=x["contrasts"]["fixed_zero"]
                scheme="independent"
            else:
                z=x["against_zero"][role]
                scheme="paired"
            r.extend([effect(z[k],scheme) for k in ("M","P")])
        label={k:fraction(k)+r"\%" for k in GRID}
        label.update(omit="Omit",blind="Blind$+$",fixed="Fixed",contrast=r"Fixed $-$ sel.")
        return base.row(label[tag],*r)
    base.output("mix_grid",[*map(grid_line,GRID),r"\midrule",grid_line("omit"),grid_line("blind"),
                             grid_line("fixed"),grid_line("contrast")])
    for m in base.MODELS:
        x=models[m]
        c=x["choice"]
        for tag,value in zip(("low","median","high"),x["full_train"],strict=True):
            put(f"{m}/train/{tag}",fmt(value))
        for unit,analysis in x["usage"].items():
            for attr in ("means","groups","crossed"):
                result=analysis[attr]
                if attr!="means":
                    counts=result["range_count"]
                    assert len(counts)==101 and counts==sorted(counts)
                    assert result["first_percent"]==next((i for i,v in enumerate(counts) if v>=19500),None)
                limit=result["first_percent"]
                put(f"{m}/use/{unit}/{attr}","none" if limit is None else str(limit)+r"\%")
            for pos in (0,5,10,25,50,100):
                put(f"{m}/use/{unit}/gap/{pos}",fmt(analysis["means"]["gap"][pos],2,True))
        assert c==lock["choices"][m]
        assert x["primary"]["seeds"]==SEEDS and x["primary"]["quartets"]==48
        empty=blind["models"][m]["primary"]
        define(f"{m}/no_stem/train",empty["training"])
        for tag in ("omit","blind"):
            define(f"{m}/no_stem/{tag}",empty["levels"][tag]["P"],False)
            for metric in ("M","P"):
                define(f"{m}/no_stem/{tag}/{metric}",empty["contrasts"][tag][metric])
        define(f"{m}/no_stem/fixed",empty["contrasts"]["vs_fixed"]["P"],True,"independent")
        row=sensitivity["models"][m]
        put(f"{m}/refined",fraction(row["choice"]["selected"]))
        for metric in ("M","P"):
            define(f"{m}/refined/{metric}",row["levels"][metric],False)
            define(f"{m}/refined/d{metric}",row["policy"][metric])
        for kind in ("selected","compromise"):
            s=c[kind]
            put(f"{m}/{kind}",fraction(s))
            for metric in ("M","P","S","single"):
                z=x["primary"]["levels"][arm(s)][metric]
                define(f"{m}/{kind}/{metric}",z,metric=="S")
                dev=next(r for r in c["grid"] if r["k"]==s)
                put(f"{m}/{kind}/dev/{metric}",fmt(dev[metric],2,metric=="S"))
        for role in (arm(0),"fixed"):
            for metric in ("M","P","single","S"):
                z=x["primary"]["levels"][role][metric]
                define(f"{m}/{role}/{metric}",z,metric=="S")
        for sample in ("primary","first_block","equal_name","all_six"):
            for tag,contrast in x[sample]["contrasts"].items():
                for metric in ("M","P"):
                    define(f"{m}/{sample}/{tag}/{metric}",contrast[metric],True,contrast["fit_scheme"])
        bound=x["primary"]["frontier"]
        assert bound["development"]==lock["penalties"][m]
        put(f"{m}/lambda",fmt(float(Fraction(bound["development"]["penalty"])),3))
        put(f"{m}/optimum",fmt(bound["test_diagnostic"]["P"]))
        put(f"{m}/gap",fmt(bound["gap"],2,True))
        for key,v in bound["lower"].items():
            put(f"{m}/bound/{key}",fmt(v,2,True))
        put(f"{m}/bound",fmt(min(bound["lower"].values()),2,True))
        for split in ("original","stress"):
            z=natural["models"][m][split]["primary"]
            assert z["seeds"]==SEEDS
            for kind in ("selected","compromise"):
                assert z[kind]["arm"]==arm(c[kind])
                for metric in ("M","P"):
                    define(f"{m}/{split}/{kind}/{metric}",z[kind]["difference"][metric])
    base.output("mix_development",graph(models,sensitivity))
    base.output("mix_board",board(models,fmt))
    base.output("mix_numbers",[r"\expandafter\def\csname stat/mix/%s\endcsname{%s}"%(k,v)
                              for k,v in sorted(macros.items())])
    return len(macros)


def render(base,research):
    folder=research/"evidence/mix"
    def read(name):
        return base.data(folder/f"{name}.json")
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    study,natural,lock,law=[read(k) for k in ("results","natural","lock","law")]
    assert study["lock"]==natural["lock"]==digest(folder/"lock.json")
    assert lock["design"]==digest(folder/"design.json")
    theory=read("theory")
    assert (theory["patterns"],theory["summaries"],len(theory["vertices"]))==(4096,56,10)
    for obj in (lock,read("design")):
        for key,val in obj["files"].items():
            assert digest(research.parents[1]/key)==val,key
    usage=read("use")
    assert usage["lock"]==study["lock"] and usage["original"]==digest(folder/"results.json")
    assert usage["recipes"]==[arm(k) for k in GRID]
    assert usage["draws"]==20000 and usage["minimum"]==19500
    for m in base.MODELS:
        study["models"][m]["usage"]=usage["models"][m]["primary"]
        train=[]
        for seed in SEEDS:
            meta=read(f"{m}/early16-{seed}")
            assert meta["steps"]==448 and meta["input"]["seed"]==seed
            assert meta["input"]["numerator"]==16 and len(meta["trace"])==448
            train.append(100*sum(t[1] for t in meta["trace"][224:])/5376)
        study["models"][m]["full_train"]=min(train),sorted(train)[2],max(train)
        assert law["new"][m]["scores"]==study["scores"][m]
        assert law["previous"][m]["scores"]==digest(research/f"evidence/review/{m}-confirmation.npz")
        for split in ("new","original","stress"):
            path=folder/f"{m}-{split}.npz"
            stamp=read(m+"-"+split)
            want=study["scores"][m] if split=="new" else natural["models"][m][split]["scores"]
            assert stamp["scores"]==digest(path)==want and stamp["lock"]==study["lock"]
    sensitivity=read("between/results")
    assert sensitivity["primary"]==study["lock"]
    assert sensitivity["supplement"]==digest(folder/"between/lock.json")
    assert sensitivity["original"]==digest(folder/"results.json")
    assert sensitivity["seeds"]==SEEDS and sensitivity["quartets"]==48
    blind=read("blind/results")
    assert blind["primary"]==study["lock"]
    assert blind["control"]==digest(folder/"blind/lock.json")
    assert blind["input"]==digest(folder/"results.json")
    for m in base.MODELS:
        assert blind["models"][m]["scores"]==digest(folder/"blind"/f"{m}-new.npz")
    return numbers(base,study,natural,lock,law,sensitivity,blind)

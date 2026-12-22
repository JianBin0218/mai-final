"""Check every page, destination, key number and print dimension of the two local PDFs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from tables import HERE, BUILD, RESEARCH, fmt
from session import facts

import numpy as np
import pymupdf as pdf

TITLE = "When to Bind a Question to Audio Memory"
AUTHOR = "Multimodal AI Final Project"
FIGURES = [1,3,4,5,6,13]
TABLES = [6,7,8,8,11,12,13,14,14,15,15,16,16,17,17,17]
APPENDICES = ["protocol","bounds","records","controls","recovery","resources","people"]
SOURCE = RESEARCH/"results.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def logs(session=False):
    for name,n in (("poster",1),) if session else (("report",17),("poster",1)):
        log = (BUILD/(name+".log")).read_text(errors="replace")
        assert f"({n} page" in log and "Output written" in log
        assert not re.search(r"Warning:|Overfull|Missing character|multiply defined|Rerun to get",log)
        file = (BUILD/(name+".pdf")).read_bytes()
        assert file.startswith(b"%PDF-") and file.rstrip().endswith(b"%%EOF")
    if session:
        return
    assert "Warning--" not in (BUILD/"report.blg").read_text()
    aux = (BUILD/"report.aux").read_text()
    labels = re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{(\d+)\}",aux)
    names = {k:(n,int(p)) for k,n,p in labels}
    assert len(names)==len(labels)
    for i,title in enumerate(APPENDICES):
        assert names["app:"+title]==(chr(65+i),11+i)
    for kind,pages in (("fig:",FIGURES),("tab:",TABLES)):
        pairs = sorted((int(n),p) for k,(n,p) in names.items() if k.startswith(kind))
        assert pairs==list(enumerate(pages,1)),pairs
    assert names["sec:discussion"]==("8",8)
    assert {s for names in re.findall(r"\\citation\{([^}]+)\}",aux) for s in names.split(",")}==set(
        re.findall(r"\\bibcite\{([^}]+)\}",aux))
    files = (BUILD/"report.fls").read_text()
    assert "INPUT ../cvpr.sty" in files
    for path in HERE.glob("*.tex"):
        if path.stem not in ("report","poster"):
            assert "INPUT ./"+path.name in files,path
    return set(re.findall(r"\\bibcite\{([^}]+)\}",aux))


def poster_evidence(page, text):
    """Check the actual answer cells, signed estimates and bar lengths on paper."""
    values = facts()
    sections = ["The Problem", "Three Ways to Store Audio",
                "How the First Question Shapes Later Answers", "When the Next Question Is Unknown",
                "Conclusion"]
    must = [TITLE, "Group 29", *sections,
            "Can a voice assistant answer a new question after the original recording is gone?",
            "Truth (A/B)", "Knock in A?", "Knock in B?", "Retrieval per method", "Frozen LM + queries",
            "Question-guided pooling", "Learned-query pooling", "Fixed (ours)", "Audio only",
            "Four vectors + current question", "Frozen reader",
            "Correct answers in training", "Bias score", "follows the first question’s correct answer",
            "What if Cued sees the next question in advance?", "Net pairs recovered per 100 trials overall",
            "Only pairs with unchanged replies, as in the first two rows of 01.",
            "48 controlled FSD50K groups", "5 runs each", "Equal training exposure",
            "A pair counts only if both answers are correct.", "Cued shares the Fixed readout (post hoc).",
            "Bind the question at retrieval.", "We asked about laughter first", "Did anyone knock?",
            "Paul Sinnett", "CC BY 3.0"]
    assert not any(term in text for term in ("95% interval", "Finding", "QR code", "One caveat", "KiB"))
    for model in ("q", "d"):
        key = model + "_"
        assert float(values[key+"fixed"]) > float(values["floor"])
        assert text.count(values[key+"fixed"]+"%")==1
        assert 0 < float(values[key+"bar"]) <= 20
        assert values[key+"label"] == "+"+values[key+"bar"]
    # Require the actual title and upper-right group tag, not just PDF metadata.
    headings = [s for b in page.get_text("dict")["blocks"] for line in b.get("lines", []) for s in line["spans"]]
    assert max(headings, key=lambda s: s["size"])["text"] == TITLE
    tag, = [s for s in headings if s["text"] == "Group 29"]
    assert tag["bbox"][0] > page.rect.width * .80 and tag["bbox"][3] < page.rect.height * .04
    # The header contains only the course, group and paper title.
    header = [s["text"] for s in headings if s["origin"][1] * 25.4 / 72 < 110]
    assert header == [AUTHOR, "Group 29", TITLE]
    # Check visible section numbers and titles, including their vertical order.
    last_bottom = 0
    for number, title in enumerate(sections, 1):
        tag, = [s for s in headings if s["text"] == f"{number:02}"]
        label, = [s for s in headings if s["text"] == title]
        assert tag["bbox"][2] < label["bbox"][0]
        assert abs(tag["origin"][1] - label["origin"][1]) < 12
        assert last_bottom < label["bbox"][1]
        last_bottom = label["bbox"][3]
    # Uncertainty and retention are discussed in the speaker guide.
    assert float(values["q_lo"])>0
    assert float(values["d_lo"].replace("−","-"))<0<float(values["d_hi"])
    assert all(t in text for t in must), [t for t in must if t not in text]
    mm = 25.4 / 72
    words = [((x+r)*mm/2,(y+b)*mm/2,w) for x,y,r,b,w,*_ in page.get_text("words")]

    def cell(x,y,label,tol=3):
        found = [w for u,v,w in words if abs(x-u)<tol and abs(y-v)<2]
        assert found==[label],(x,y,label,found)

    # Keep ground truth separate from the two predictions for the knock question.
    for y,truth_a,truth_b,reply_a in ((254,"Yes","Yes","No"), (299,"No","No","No"),
                                     (344,"Yes","No","Yes")):
        cell(550,y,truth_a)
        cell(579,y,truth_b)
        cell(655,y,reply_a)
        cell(754,y,"No")
    fills = [[v*mm for v in path["rect"]] for path in page.get_drawings() if path["type"]=="f"]
    # Each writer has four stored vectors. Only the first two see the first question.
    for name,x,y in (("LM",46,464), ("Cued",52,505), ("Fixed",53,546)):
        cell(x,y,name)
        if name=="Fixed":
            cell(222,y,"only")
        else:
            cell(197,y,"First")
            cell(236,y,"question")
        vectors = [round(l) for l,t,r,b in fills if 490<l<532 and abs((t+b)/2-y)<.1]
        assert vectors == [497,506,515,524]
    for m,row,x in (("q",720,192),("d",758,513)):
        for key,mid in (("agree",217),("oppose",350)):
            cell(mid,row,values[m+"_"+key])
        cell(786,row,values[m+"_label"],6)
        net = [r-l for l,t,r,b in fills if abs(l-561)<.1 and abs((t+b)/2-row)<.1]
        assert len(net)==1 and abs(net[0]-8.7*float(values[m+"_bar"]))<.1
        for key,y in (("lm",916),("early",952),("fixed",988)):
            label = values[m+"_"+key]
            cell(x+273,y,label+"%",14)
            bars = sorted(r-l for l,t,r,b in fills if abs(l-x)<.1 and abs((t+b)/2-y)<.1)
            assert len(bars)==2 and abs(bars[1]-207)<.1 and abs(bars[0]-2.07*float(label))<.1
    # Section 05 revisits the same clips, seed and yes-first option order as 01.
    evidence = RESEARCH/"evidence"
    example = json.loads((evidence/"review/witness.json").read_bytes())
    scores = evidence/"qwen-fresh.npz"
    assert sha(scores.read_bytes()) == example["scores"]["qwen"]
    group, target = example["group_index"], example["target"]
    assert target == 2 and "laughing" in example["stems"][example["cues"][2]]
    with np.load(scores) as data:
        # Cued uses the laughter prompt to write. Fixed has no prompt axis.
        cued = data["intervention"][group,0,example["clips"],target,2,0,:]
        fixed = data["fixed"][group,0,example["clips"],target,0,:]
    assert (cued.argmax(-1)==0).tolist() == [False,False]
    assert (fixed.argmax(-1)==0).tolist() == [True,False]
    cell(650,1097,"Cued")
    cell(768,1097,"Fixed")
    for x,logits in ((639,cued),(757,fixed)):
        for y,choice in zip((1125,1153),logits.argmax(-1)):
            cell(x,y,("Yes","No")[choice])
    assert not page.get_images()  # Preserve the vector traces and bars.


def inspect(kind,refs):
    poster = kind=="poster"
    path = BUILD/(kind+".pdf")
    images,texts,links = [],[],Counter()
    with pdf.open(path) as doc:
        assert not doc.is_repaired and not doc.is_encrypted
        assert doc.metadata["title"]==TITLE and doc.metadata["author"]==AUTHOR
        assert len(doc)==(1 if poster else 17)
        targets = set()
        dest = doc.resolve_names()
        toc = doc.get_toc()
        if not poster:
            assert [p for lv,_,p in toc if lv==1]==[1,1,2,3,4,5,6,8,9,*range(11,18)]
            assert all(1<=p<=17 for _,_,p in toc)
            assert {v[5:] for v in dest if v.startswith("cite.")}==refs
            for label,pages in (("figure",FIGURES),("table",TABLES)):
                assert sorted(v["page"]+1 for k,v in dest.items() if k.startswith(label+".caption."))==pages
        fonts = {font[0] for page in doc for font in page.get_fonts()}
        for xref in fonts:
            name,_,tag,data = doc.extract_font(xref)
            assert xref and data and tag!="Type3",(tag,name)
        for pg,page in enumerate(doc,1):
            text = page.get_text()
            assert len(text)>500 and "??" not in text and "\ufffd" not in text,pg
            texts.append(" ".join(text.split()).replace("−","-"))
            if poster:
                assert abs(page.rect.width*25.4/72-841)<.05 and abs(page.rect.height*25.4/72-1189)<.05
                spans = [s for b in page.get_text("dict")["blocks"] for l in b.get("lines",[]) for s in l["spans"]]
                assert all(s["size"]>=24 for s in spans)
                poster_evidence(page," ".join(text.split()).replace("‐","-"))
                assert all(pdf.Rect(73,36,2311,3337).contains(s["bbox"]) for s in spans)
            else:
                assert tuple(page.rect)==(0,0,612,792)
                assert text.rstrip().endswith("\n"+str(pg))
                for word in page.get_text("words"):
                    x,y,r,b = word[:4]
                    assert 54<x<r<559 and 67<y<b<750,(pg,word)
            for link in page.get_links():
                assert page.rect.contains(link["from"])
                if link["kind"]==pdf.LINK_URI:
                    assert not poster and pg in (9,10) and link["uri"].startswith("https://")
                    links["web"]+=1
                else:
                    assert link["kind"] in (pdf.LINK_NAMED,pdf.LINK_GOTO)
                    if link.get("nameddest"):
                        key = link["nameddest"]
                        targets.add(key)
                        assert 0<=dest[key]["page"]<len(doc)
                    else:
                        assert 0<=link["page"]<len(doc)
                    links["internal"]+=1
            pix = page.get_pixmap(matrix=pdf.Matrix(1.5,1.5),alpha=False)
            images.append(sha(pix.samples))
        for i in range(1,doc.xref_length()):
            obj = doc.xref_object(i)
            assert all(tag not in obj for tag in ("/GoToR","/Launch","/JavaScript","/EmbeddedFile"))
    assert TITLE in texts[0] and AUTHOR in texts[0] and len(set(images))==len(images)
    if poster:
        assert not links and "Full paper" not in texts[0]
    else:
        assert links["internal"]>=70 and {"appendix."+s for s in "ABCDEFG"}<=targets
        assert "References" in texts[8]
    print(path.name,len(images),"pages",len(fonts),"embedded fonts",dict(links))
    return texts,dict(sha256=sha(path.read_bytes()),pages=images,fonts=len(fonts),links=dict(links),bookmarks=len(toc))


TABLE_FILES = {
    6: ("mix_cues",), 7: ("mix_grid",), 8: ("transfer_rows","review_natural"),
    12: ("limits_rows",), 13: ("review_budgets",), 14: ("other_rows","decomposition_rows"),
    15: ("review_confirmation","review_terms"), 16: ("ablation_rows","benchmark_rows"),
    17: ("review_sensitivity","review_extend","review_strict"),
}


def printed_tables(report):
    """Check every signed decimal cell and its multiplicity on the correct printed page."""
    total=0
    def values(text):
        return Counter(re.findall(r"[-+]?\d+\.\d+",text.replace("−","-")))
    for page,files in TABLE_FILES.items():
        printed=values(report[page-1])
        expected=Counter()
        for name in files:
            folder=HERE.parent/"reuse" if name=="limits_rows" else BUILD
            tex=(folder/(name+".tex")).read_text()
            assert "phantom" not in tex and "LAYOUT" not in tex
            nums=values(tex)
            assert nums,name
            expected.update(nums)
        missing=expected-printed
        assert not missing,(page,missing)
        total+=sum(expected.values())
    print(total,"decimal entries in",sum(map(len,TABLE_FILES.values())),"numerical tables agree with the PDF.")


def evidence(report,poster):
    inputs = json.loads((BUILD/"sources.json").read_bytes())
    assert inputs["four_query/results.json"]==sha(SOURCE.read_bytes())
    for name,stamp in inputs.items():
        assert sha((RESEARCH.parent/name).read_bytes())==stamp,name
    def load(name):
        assert "four_query/"+name+".json" in inputs,name
        return json.loads((RESEARCH/(name+".json")).read_bytes())
    def followup(name):
        return load("evidence/review/"+name)
    def require(text,expected):
        assert all(s in text for s in expected),[s for s in expected if s not in text]
    study=load("results")
    held=load("transfer")
    merge=load("merging")
    diagnostics=load("prediction_check")["models"]
    trial=load("evidence/natural/results")
    assert trial["lock"]==inputs["four_query/evidence/natural/lock.json"]
    assert all(f"four_query/evidence/natural/{k}.json" in inputs
               for k in ("sources","development","supervised","lock","results"))
    assert all("four_query/"+k+".json" in inputs for k in ("width","human"))
    for name in ("report","poster"):
        assert "LAYOUT" not in (BUILD/(name+".log")).read_text(errors="replace")
    printed_tables(report)
    def mixed(name):
        return load("evidence/mix/"+name)
    x=mixed("results")
    h=mixed("natural")
    lock=mixed("lock")
    usage=mixed("use")
    assert usage["lock"]==x["lock"] and usage["original"]==inputs["four_query/evidence/mix/results.json"]
    assert usage["draws"]==20000 and usage["minimum"]==19500
    assert usage["recipes"]==["early00","early01","early02","early04","early08","early12","early16"]
    theory=mixed("theory")
    omitted=mixed("blind/results")
    finer=mixed("between/results")
    assert omitted["primary"]==finer["primary"]==x["lock"]
    assert omitted["input"]==finer["original"]==inputs["four_query/evidence/mix/results.json"]
    require(report[6],["Omit","Blind"])
    assert x["lock"]==h["lock"]==inputs["four_query/evidence/mix/lock.json"]
    assert lock["design"]==inputs["four_query/evidence/mix/design.json"]
    assert lock["cohort"]==dict(parents=192,names=24,first_block=32,earlier_40_overlap=43,
                                 outside_history=3,groups=48)
    assert theory["patterns"]==4096 and len(theory["vertices"])==10
    assert x["draws"]==20000 and h["draws"]==100000
    assert h["previous"]["positive"]==54 and h["previous"]["always_yes"]==67.5
    require(report[16],["67.5","54","-2.50"])
    require(report[10],["192","43","32"])
    require(" ".join(report[5:7]),["108","160","88","192"])
    require(re.sub(r"(?<=[a-z])- (?=[a-z])","",report[11]),["56 summaries","10 vertices","48 without","9 vertices"])
    require(report[12],["10,752","1,536","448","384","1,152"])
    require(report[16],["720","296","100,000","251","88","24"])
    for m,a in x["models"].items():
        choice=a["choice"]
        assert choice==lock["choices"][m]
        assert choice["seed"]==17 and [v["k"] for v in choice["grid"]]==[0,1,2,4,8,12,16]
        chosen=min((r for r in choice["grid"] if r["M"]>=choice["grid"][0]["M"]-5),
                  key=lambda r:(-r["P"],-r["M"],r["k"]))
        assert chosen["k"]==choice["selected"]
        data=a["primary"]
        for unit,metric in (("pair",("M","P")),("single",("original_single","single"))):
            observed=usage["models"][m]["primary"][unit]
            for i in range(101):
                lv=data["levels"]
                original,changed=metric
                target=lv["fixed"][changed]["mean"]
                assert abs(target-lv["fixed"][original]["mean"])<1.e-9
                highest=max(((100-i)*lv[k][original]["mean"]+i*lv[k][changed]["mean"])/100 for k in usage["recipes"])
                assert abs(target-highest-observed["means"]["gap"][i])<1.e-8
            d=observed["crossed"]
            first=next((i for i,n in enumerate(d["range_count"]) if n>=19500),None)
            assert first==d["first_percent"]
            if first is not None:
                require(report[7],[str(first)+"%"])
        blank=omitted["models"][m]["primary"]
        refined=finer["models"][m]["choice"]
        extra=refined["extra"]
        assert refined["primary"]==choice["selected"] and [r["k"] for r in extra]==[5,6,7]
        eligible=[r for r in choice["grid"]+extra if r["M"]>=choice["grid"][0]["M"]-5]
        assert max(eligible,key=lambda r:(r["P"],r["M"],-r["k"]))["k"]==refined["selected"]
        assert blank["seeds"]==data["seeds"]==finer["seeds"]
        for k in ("omit","blind"):
            v=blank["levels"][k]
            assert v["M"]==v["P"]
            require(report[6],[fmt(v["P"]["mean"])])
            for metric in ("M","P"):
                delta=blank["contrasts"][k][metric]
                assert abs(v[metric]["mean"]-data["levels"]["early00"][metric]["mean"]-delta["mean"])<1.e-8
                require(report[6],[fmt(z,2,True) for z in [delta["mean"],*delta["paired"]]])
        assert data["quartets"]==48 and data["seeds"]==[23,41,53,67,79]
        assert data["frontier"]["development"]==lock["penalties"][m]
        assert a["first_block"]["quartets"]==32 and a["all_six"]["seeds"]==[17]+data["seeds"]
        assert all(len(a["by_name"][r])==24 for r in data["levels"])
        selected=f'early{choice["selected"]:02d}'
        assert data["contrasts"]["policy"]["fit_scheme"]=="paired"
        assert data["contrasts"]["fixed_selected"]["fit_scheme"]=="independent"
        for tag,ref,method in (("policy","early00","paired"),("fixed_selected",selected,"independent"),
                               ("fixed_zero","early00","independent")):
            target=selected if tag=="policy" else "fixed"
            f=data["contrasts"][tag]
            for k in ("M","P"):
                diff=data["levels"][target][k]["mean"]-data["levels"][ref][k]["mean"]
                assert abs(diff-f[k]["mean"])<1.e-8
                if not (tag=="policy" and target=="early00"):
                    require(report[6],[fmt(v,2,True) for v in (f[k]["mean"],*f[k][method])])
            ok=all(f["P"][key][0]>0 and f["M"][key][0]>=-5 for key in ("groups",method))
            ok=ok and all(f["level"][key][0]>50 for key in ("groups","paired"))
            assert ok==data["decisions"][tag]
        for tag,level in data["levels"].items():
            if tag in (selected,"fixed"):
                require(poster,[fmt(level["P"]["mean"],1)+"%"])
            require(report[6],[fmt(level[key]["mean"]) for key in ("M","P")])
        for record in (x["previous"][m],a["cued"]):
            assert len(record["omit"])==6
            z=record["all"]
            require(report[5],[fmt(z[k]["mean"]) for k in ("M","P","D")])
            require(report[5],[fmt(z[k]["mean"],2,True) for k in ("gain","outside","gain_I","S")])
            if record is a["cued"]:
                g=z["gain_I"]
                require(poster,[fmt(g["mean"],1,True)])
                require(poster,[fmt(sum(z["P"]["by_seed"][1:])/5,1)+"%"])
            assert abs(z["gain_I"]["mean"]-(z["won_I"]["mean"]-z["lost_I"]["mean"]))<1.e-8
            bounds=record["bounds"]
            assert bounds["MPSD"][0]<=bounds["observed"]<=bounds["MPSD"][1]
            require(report[5],[fmt(v,2,True) for v in bounds["MPSD"]])
        for split,n in (("original",100),("stress",20)):
            r=h["models"][m][split]
            assert r["files"]==n and r["swaps"]==n//2
            assert r["primary"]["selected"]["arm"]==selected
            assert r["primary"]["seeds"]==data["seeds"]
        assert a["cued"]["primary"]==all(a["cued"]["pass_components"][k] for k in ("gain","outside"))
    dash=x["previous"]["dasheng"]
    assert sum(r["outside"]["paired"][0]<=0 for r in dash["omit"].values())==5
    assert dash["equal_name"]["outside"]["paired"][0]<0
    assert abs(x["previous"]["qwen"]["bounds"]["MPSD"][0]-5.6510416667)<1.e-8
    assert mixed("law")["previous"]["dasheng"]["all"]["crossed"][0]>0
    control=followup("controlled")
    decisions=control["splits"]["confirmation"]["decisions"]
    assert decisions["cued"]["outside_joint"] and not decisions["cued"]["invariant_joint"]
    assert {k for k,d in decisions.items() if d["repair"]}=={"matched","cued","tuned"}
    assert all(v["repair"]==v["independent_repair"] for v in decisions.values())
    confirm=control["splits"]["confirmation"]["models"]
    assert confirm["dasheng"]["nonpilot"]["cued"]["outside"]["crossed"][0]<0
    for backbone,d in confirm.items():
        assert all((d["all"][k]["fixed_minus_M"]["crossed"][0]>=-5)==(backbone=="dasheng")
                   for k in ("equal","selected"))
        assert (d["all"]["cued"]["gain_I"]["crossed"][0]>0)==(backbone=="qwen")
    natural=followup("human")
    budget=followup("budget")
    scope=followup("natural_cues")
    assert control["draws"]==20000 and natural["draws"]==scope["draws"]==100000
    assert len(natural["matched"])==len(natural["lab"])==10
    assert set(natural["matched"]).isdisjoint(natural["lab"])
    assert budget["lock"]==inputs["four_query/evidence/review/lock-controlled.json"]
    assert len(followup("parents")["groups"])==40 and len(followup("stress")["recordings"])==20
    assert followup("witness")["counts"]=={"qwen":8,"dasheng":10}
    for m,model in study["models"].items():
        r=model["fresh"]["all"]["source"]
        first=diagnostics[m]["first"]
        require(" ".join(report[2:4]),[fmt(first[k]["agreement"]["mean"]) for k in ("agree","oppose")])
        assert r["P"][0]>r["matched_P"][0] and r["current_P"][0]>r["earlier_P"][0]
        require(report[15],[fmt(r[k][0]) for k in ("P","repeat_P","wider","original_P","short_P","current_P","earlier_P","prior_P")])
        transfer=held["models"][m]["estimates"]["source"]
        require(report[7],[fmt(transfer[k][0]) for k in ("matched_M","matched_P","original_P","frame_P","keys_P","values_P","P","single")])
        for item in merge["models"][m].values():
            u=item["estimates"]["source"]
            require(report[15],[fmt(u[k][0]) for k in ("mean_P","local_P","global_P","mean_dense_P","local_dense_P","global_dense_P","P")])
        test=trial["models"][m]["evaluation"]["full"]
        rates=test["summary"]
        gates=trial["decision"]
        assert gates["selected"]=="difference"
        assert not gates["gain"] and not gates["task"] and not gates["weighting_helps_accuracy"]
        assert gates["supervised"]["delta_reduces_error"] and not gates["supervised"]["delta_improves_accuracy"]
        for mode in ("groups","crossed"):
            verdict=test["checks"][mode]
            assert verdict["wide"]["passed"]==(m=="dasheng")
            assert verdict["primary"]["gain"]==(m=="dasheng")
            for arm in ("labels","labels_delta"):
                assert verdict[arm]["passed"]
                assert verdict["secondary_"+arm]["gain"]==(m=="qwen")
        strict=trial["models"][m]["evaluation"]["intact"]
        assert (strict["recordings"],strict["clusters"])==(48,24)
        require(report[7],[fmt(rates[k]["redirect_pair"]["mean"]) for k in ("matched","native","text","wide","difference","labels")])
        require(report[7],[fmt(rates["matched"]["match_pair"]["mean"])])
        cell=test["contrasts"]["labels-simple"]["redirect_pair"]
        assert cell["crossed"][0]<=cell["mean"]<=cell["crossed"][1]
        recipe=budget["models"][m]
        for k in ("equal","cued","fixed"):
            assert [recipe["recipes"][k][x] for x in ("exposures","updates","batch")]==[10752,448,24]
        assert all(len(v["candidates"])==8 for v in recipe["selection"].values())
        for cohort,n in (("discovery",80),("confirmation",40)):
            d=control["splits"][cohort]["models"][m]
            assert d["groups"]==n
            for name,run in d["all"].items():
                count=lambda key:run[key]["mean"]
                assert abs(count("M")-count("P")-count("gain"))<1.e-8
                assert abs(count("gain")-sum(count("gain_"+s) for s in "EBI"))<1.e-8
                if name=="fixed":
                    assert count("S")==count("gain")==0
                else:
                    if cohort=="confirmation":
                        require(report[14],[fmt(count("M")),fmt(count("P")),fmt(count("S"),2,True)])
                    require(report[14],[fmt(count("gain_"+s),2,True) for s in "EBI"])
        now=control["splits"]["confirmation"]["models"][m]["all"]
        for field in ("gain","outside","gain_I","M","P","S"):
            assert abs(now["cued"][field]["mean"]-x["previous"][m]["all"][field]["mean"])<1e-8
        record=natural["models"][m]
        assert [(record[k]["standard"]["n_files"],record[k]["standard"]["fits"]) for k in
                ("six","ten","sixteen","stress")]==[(100,6),(100,10),(100,16),(20,10)]
        ten=record["ten"]
        assert (ten["intact"]["groups"],ten["novel_stems"]["pairs"],ten["unanimous"]["pairs"])==(24,251,103)
        lab=ten["standard"]
        adapt=lab["contrasts"]["adapt"]
        require(report[16],[fmt(x,2,True) for x in (adapt["mean"],*adapt["independent"])])
        if m=="qwen":
            require(report[7],["2015","48.64%","3.63%","63.25","69.38%"])
        diff=lab["contrasts"]["original"]
        require(report[7],[fmt(x,2,True) for x in (diff["mean"],*diff["independent"])])
        law=followup(m+"-six-law")
        assert law["passing"]=={"qwen":296,"dasheng":720}[m]
        assert len(law["by_alignment"])==720 and law["alignment_count"]==720
    replay=followup("retrieval")
    for m,flips in (("qwen",268),("dasheng",413)):
        p=replay["models"][m]
        assert sum(v["n"] for v in p["decisions"].values())==56000
        assert sum(v["changed"] for v in p["decisions"].values())==flips
        assert all(p["same_decisions"].values())
        assert natural["models"][m]["ten"]["standard"]["decision"]["independent"]["task"]==(m=="dasheng")
        assert not natural["models"][m]["stress"]["standard"]["decision"]["independent"]["task"]
    stable=followup("stability/results")
    assert followup("stability/lock")["design"]==inputs["four_query/evidence/review/stability/design.json"]
    assert stable["draws"]==100000 and stable["lock"]==inputs["four_query/evidence/review/stability/lock.json"]
    thirty=stable["samples"]["thirty"]
    assert thirty["timing"]["reference"]["flags"]==[] and thirty["timing"]["wide"]["flags"]==[4124]
    for split,groups in (("original",50),("stress",10)):
        sample=thirty[split]
        z=sample["standard"]
        assert (z["groups"],z["fits"])==(groups,30)
        assert sample["scores"]==followup("stability/"+split)["scores"]
        assert all(d["task"] and d["wide_gain"] and d["raw_retention"] for d in z["decision"].values())
        c=sample["contrasts"]["original"]
        assert c["shift"]["independent"][0]==0<c["shift"]["mean"]
        require(report[16],[fmt(x,2,True) for x in (c["first"]["mean"],*c["first"]["independent"])])
    shift=thirty["original"]["contrasts"]["original"]["shift"]
    require(report[16],[fmt(x,2,True) for x in (shift["mean"],*shift["independent"])])
    require(report[16],["4124",fmt(thirty["original"]["per_fit"]["lab"][23])+"%"])
    require(report[7],["30 further fits"])
    print(len(inputs),"source digests. Main estimates and poster agree with the controlled and natural replays.")


def main():
    assert __debug__
    if "--session" in sys.argv:
        logs(session=True)
        _,board = inspect("poster",set())
        (BUILD/"session-verified.json").write_text(json.dumps(dict(poster=board,renderer=pdf.__version__)))
        print("A0 portrait. Answer cells, estimates and bars checked. No poster links.")
        return
    refs = logs()
    report,a = inspect("report",refs)
    poster,b = inspect("poster",refs)
    evidence(report,poster[0])
    proof = dict(report=a,poster=b,citations=len(refs),figures=len(FIGURES),tables=len(TABLES),renderer=pdf.__version__)
    (BUILD/"verified.json").write_text(json.dumps(proof,indent=2,sort_keys=True)+"\n")
    print(len(refs),"references. Eight main pages and seven appendix pages. A0 portrait.")


if __name__=="__main__":
    main()

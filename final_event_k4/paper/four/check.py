"""Check every page, destination, key number and print dimension of the two local PDFs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from tables import HERE, BUILD, RESEARCH, fmt

try:
    import pymupdf as pdf
except ModuleNotFoundError:
    sys.path.append(str(HERE.parent/"study/build/browser-deps"))
    import pymupdf as pdf

TITLE = "When to Bind a Question to Audio Memory"
AUTHOR = "Multimodal AI Final Project"
FIGURES = [1,3,4,5,7,13]
TABLES = [6,7,8,8,11,12,13,14,14,15,15,16,16,17,17,17]
APPENDICES = ["protocol","bounds","records","controls","recovery","resources","people"]
SOURCE = RESEARCH/"results.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def logs():
    for name,n in (("report",17),("poster",1)):
        log = (BUILD/(name+".log")).read_text(errors="replace")
        assert f"({n} page" in log and "Output written" in log
        assert not re.search(r"Warning:|Overfull|Missing character|multiply defined|Rerun to get",log)
        file = (BUILD/(name+".pdf")).read_bytes()
        assert file.startswith(b"%PDF-") and file.rstrip().endswith(b"%%EOF")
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
                assert all(s["size"]>=20 for s in spans)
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
                    assert pg in (9,10) and link["uri"].startswith("https://")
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
    if not poster:
        assert links["internal"]>=70 and {"appendix."+s for s in "ABCDEFG"}<=targets
        assert "References" in texts[8]
    print(path.name,len(images),"pages",len(fonts),"embedded fonts",dict(links))
    return texts,dict(sha256=sha(path.read_bytes()),pages=images,fonts=len(fonts),links=dict(links),bookmarks=len(toc))


TABLE_FILES = {
    6: ("test_rows",), 7: ("review_confirmation",), 8: ("transfer_rows","review_natural"),
    12: ("limits_rows",), 13: ("review_budgets",), 14: ("other_rows","decomposition_rows"),
    15: ("review_discovery","review_terms"), 16: ("ablation_rows","benchmark_rows"),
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
    require(poster,["1,344","192","1,888","448","10,752","Matched+","40 new groups"])
    require(report[5],["65.16","6.78","65.74","58.96","64.28","11.15"])
    require(re.sub(r"(?<=[a-z])- (?=[a-z])","",report[11]),["12 bounding","48 distinct"])
    require(report[12],["10,752","1,536","448","384","1,152"])
    require(report[16],["720","296","100,000","251","88","24"])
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
    require(poster,[fmt(confirm["qwen"]["all"]["equal"]["fixed_minus_M"]["crossed"][0],2,True)])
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
        require(poster,[fmt(first["oppose"]["agreement"]["mean"])])
        require(" ".join(report[5:7]),[fmt(r[k][0]) for k in ("matched_P","P","current_P","earlier_P")])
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
        require(report[7],[fmt(x,2,True) for x in (cell["mean"],*cell["crossed"])])
        recipe=budget["models"][m]
        for k in ("equal","cued","fixed"):
            assert [recipe["recipes"][k][x] for x in ("exposures","updates","batch")]==[10752,448,24]
        assert all(len(v["candidates"])==8 for v in recipe["selection"].values())
        for cohort,n,p in (("discovery",80,15),("confirmation",40,7)):
            d=control["splits"][cohort]["models"][m]
            assert d["groups"]==n
            for name,run in d["all"].items():
                count=lambda key:run[key]["mean"]
                assert abs(count("M")-count("P")-count("gain"))<1.e-8
                assert abs(count("gain")-sum(count("gain_"+s) for s in "EBI"))<1.e-8
                if name=="fixed":
                    assert count("S")==count("gain")==0
                else:
                    require(report[p-1],[fmt(count("M")),fmt(count("P")),fmt(count("S"),2,True)])
                    require(report[14],[fmt(count("gain_"+s),2,True) for s in "EBI"])
        now=control["splits"]["confirmation"]["models"][m]["all"]
        for k in ("equal","cued","fixed"):
            require(poster,[fmt(now[k][t]["mean"],1)+"%" for t in ("M","P")])
        require(poster,[fmt(now["cued"][k]["mean"],2,True) for k in ("gain","outside","gain_I","S")])
        require(poster,[fmt(now["equal"]["fixed_minus_M"]["mean"],2,True)])
        record=natural["models"][m]
        assert [(record[k]["standard"]["n_files"],record[k]["standard"]["fits"]) for k in
                ("six","ten","sixteen","stress")]==[(100,6),(100,10),(100,16),(20,10)]
        ten=record["ten"]
        assert (ten["intact"]["groups"],ten["novel_stems"]["pairs"],ten["unanimous"]["pairs"])==(24,251,103)
        lab=ten["standard"]
        adapt=lab["contrasts"]["adapt"]
        require(report[7],[fmt(x,2,True) for x in (adapt["mean"],*adapt["independent"])])
        if m=="qwen":
            require(report[7],["2015","48.64%","3.63%","63.25","69.38%"])
        diff=lab["contrasts"]["original"]
        require(poster,[fmt(x,2,True) for x in (diff["mean"],*diff["independent"])])
        require(poster,[fmt(lab["summary"]["lab"]["P"]["mean"])+"%"])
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
    require(poster,["30", "same files"])
    print(len(inputs),"source digests. Main estimates and poster agree with the controlled and natural replays.")


def main():
    assert __debug__
    refs = logs()
    report,a = inspect("report",refs)
    poster,b = inspect("poster",refs)
    evidence(report,poster[0])
    proof = dict(report=a,poster=b,citations=len(refs),figures=len(FIGURES),tables=len(TABLES),renderer=pdf.__version__)
    (BUILD/"verified.json").write_text(json.dumps(proof,indent=2,sort_keys=True)+"\n")
    print(len(refs),"references. Eight main pages and seven appendix pages. A0 portrait.")


if __name__=="__main__":
    main()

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
TABLES = [6,7,8,11,12,14,14,15,15,16,16,17,17]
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


def evidence(report,poster):
    inputs = json.loads((BUILD/"sources.json").read_bytes())
    assert inputs["four_query/results.json"]==sha(SOURCE.read_bytes())
    for name,stamp in inputs.items():
        assert sha((RESEARCH.parent/name).read_bytes())==stamp,name
    study = json.loads(SOURCE.read_bytes())
    held,merge = [json.loads((RESEARCH/(k+".json")).read_bytes()) for k in ("transfer","merging")]
    natural = RESEARCH/"evidence/natural"
    trial = json.loads((natural/"results.json").read_bytes())
    assert trial["lock"]==inputs["four_query/evidence/natural/lock.json"]
    assert all(f"four_query/evidence/natural/{k}.json" in inputs
               for k in ("sources","development","supervised","lock","results"))
    assert all("four_query/"+k+".json" in inputs for k in ("width","transfer","human","merging","prediction_check"))
    def require(text,expected):
        assert all(s in text for s in expected),[s for s in expected if s not in text]
    require(poster,["1,344","192","1,888"])
    require(report[5],["65.16","6.78","65.74","58.96","64.28","11.15"])
    require(" ".join(report[6:8]),["65.31","83.13","37.80","48.17"])
    diagnostics = json.loads((RESEARCH/"prediction_check.json").read_bytes())["models"]
    for m,model in study["models"].items():
        r = model["fresh"]["all"]["source"]
        first = diagnostics[m]["first"]
        audit = diagnostics[m]["transfer"]["both_orders"]
        require(" ".join(report[6:8]),[fmt(v,2,True) for v in (audit["mean"],*audit["crossed"])])
        require(" ".join(report[2:4]),[fmt(first[k]["agreement"]["mean"]) for k in ("agree","oppose")])
        require(poster,[fmt(first["oppose"]["agreement"]["mean"])])
        t = held["models"][m]
        require(" ".join(report[6:8]+[report[15]]),[fmt(t["names"]["P"]["average"]),fmt(t["without_pilot"]["source"]["P"][0])])
        require(report[0],[fmt(r[k][0]) for k in ("matched_P","P","delta_M")])
        require(report[6],[fmt(r[k][0]) for k in ("matched_M","matched_P","P","old4_P","full_P","earlier_P","current_P","single")])
        require(report[15],[fmt(r[k][0]) for k in ("P","repeat_P","wider","original_P","short_P","current_P","earlier_P","prior_P")])
        require(poster,[fmt(r[k][0],1)+"%" for k in ("matched_M","matched_P","P")])
        require(poster,[fmt(r[k][0]) for k in ("current_P","earlier_P","P","delta_P")])
        transfer = held["models"][m]["estimates"]["source"]
        require(poster,[fmt(transfer[k][0])+"%" for k in ("matched_M","frame_P","P")])
        require(report[7],[fmt(transfer[k][0]) for k in ("matched_M","matched_P","original_P","frame_P","keys_P","values_P","P","single")])
        test = trial["models"][m]["evaluation"]["full"]
        rates = test["summary"]
        def learn(arms):
            return [fmt(rates[k]["redirect_pair"]["mean"]) for k in arms]
        assert trial["decision"]["selected"]=="difference"
        require(report[7],learn(("matched","native","text","quarter","wide","difference","labels")))
        require(report[7],[fmt(rates["matched"]["match_pair"]["mean"])])
        require(poster,[fmt(rates["labels"]["redirect_pair"]["mean"])+"%"])
        require(report[16],learn(("wide","cal_wide","simple","direct","difference","labels","labels_delta")))
        gates = trial["decision"]
        assert not gates["gain"] and not gates["task"] and not gates["weighting_helps_accuracy"]
        assert gates["supervised"]["delta_reduces_error"] and not gates["supervised"]["delta_improves_accuracy"]
        for mode in ("groups","crossed"):
            verdict = test["checks"][mode]
            assert verdict["wide"]["passed"]==(m=="dasheng")
            assert verdict["primary"]["gain"]==(m=="dasheng")
            for arm in ("labels","labels_delta"):
                assert verdict[arm]["passed"]
                assert verdict["secondary_"+arm]["gain"]==(m=="qwen")
        strict = trial["models"][m]["evaluation"]["intact"]
        assert (strict["recordings"],strict["clusters"])==(48,24)
        error = trial["models"][m]["margin_error"]["labels_delta-labels"]["difference"]
        gain = strict["contrasts"]["labels-wide"]["redirect_pair"]
        for item in (error,gain):
            require(report[16],[fmt(x,2,True) for x in (item["mean"],*item["crossed"])])
        require(report[7],[fmt(test["contrasts"]["labels-matched"]["match_pair"]["crossed"][0],2,True)])
        for page,key,metric,mode in (
                (7,"difference-wide","redirect_pair","crossed"),(7,"labels-wide","redirect_pair","crossed"),
                (7,"wide-matched","match_pair","groups"),(7,"wide-matched","redirect_pair","groups"),
                (16,"difference-direct","redirect_pair","crossed"),(16,"labels_delta-labels","redirect_pair","crossed")):
            cell = test["contrasts"][key][metric]
            require(report[page],[fmt(x,2,True) for x in (cell["mean"],*cell[mode])])
        for test in merge["models"][m].values():
            r = test["estimates"]["source"]
            require(report[15],[fmt(r[k][0]) for k in ("mean_P","local_P","global_P","mean_dense_P","local_dense_P","global_dense_P","P")])
    print(len(inputs),"source digests. Main estimates and printed percentages agree.")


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

"""Offline browser checks for the saved decisions, navigation and both screen widths."""
from pathlib import Path
import json
import os
import sys
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
BUILD = HERE/"build"


def exercise(browser,path):
    ctx = browser.new_context(offline=True,viewport={"width":1220,"height":1000})
    errors = []
    page = ctx.new_page()
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("console",lambda m:errors.append(m.text) if m.type=="error" else None)
    page.goto(path.as_uri())
    assert not errors,errors
    cohorts = json.loads(page.locator("#data").text_content())
    assert set(cohorts)=={"fresh","transfer","confirmation","mixed","replication"}
    assert cohorts["mixed"]["groups"]==cohorts["replication"]["groups"]
    assert cohorts["mixed"]["seeds"]==[23,41,53,67,79] and cohorts["replication"]["seeds"]==[17,23,41,53,67,79]
    assert page.locator("#study").input_value()=="mixed"
    checked = 0
    for split,data in cohorts.items():
        assert data["groups"] and not any("audio" in g for g in data["groups"])
        page.locator("#study").select_option(split)
        assert not page.locator("audio").count()
        active=page.evaluate("()=>model")
        newer=split in ("mixed","replication")
        focus=data["models"][active].get("focus")
        assert page.locator("#reference").input_value()==(focus or {"fresh":"matched","transfer":"frame","confirmation":"equal"}[split])
        assert page.locator("#trainPanel").is_visible()==newer
        for component in ("#usage","#criteria"):
            assert page.locator(component).is_visible()==(split=="mixed")
        for m in ("qwen","dasheng"):
            page.locator("#"+m).click()
            assert page.locator("#"+m).get_attribute("aria-pressed")=="true"
            if split=="mixed":
                page.locator("#recipeControls .lock").click()
            for k,r in data["models"][m]["readers"].items():
                factor=4 if k.startswith("early") or k in ("matched","equal","selected") else (3 if k in ("cued","tuned") else 1)
                n = len(data["groups"])*r["n"]*32*factor
                assert len(r["letters"])==n and set(r["letters"])<={"A","B","="}
                result = page.evaluate("k=>totals(k)",k)
                assert result["n"]==n//factor
                if r.get("diagnostic"):
                    check=page.evaluate("key=>auditCues(key)",k)
                    assert all(abs(check[name]-v)<1.e-9 for name,v in r["diagnostic"].items())
                    page.locator("#cueWriter").select_option(k)
                    assert page.locator("#cueRows tr").count()==3
                    left,right=r["limits"]
                    assert left<=0 and left-1.e-8<=r["diagnostic"]["gain_I"]<=right+1.e-8
                    assert page.locator("#identified .measure").count()==2
                    d=check["D"]
                    a,b=r["limits_d"]
                    assert left-1.e-8<=a<=check["gain_I"]+1.e-8 and check["gain_I"]<=b+1.e-8<=right+2.e-8
                    assert abs(a-max(-r["p"],r["m"]+d-100))<1.e-8 and abs(b-min(d,r["m"],100+r["m"]-2*r["p"]-d))<1.e-8
                    assert page.locator("#cueRate .range").count()==(3 if split=="confirmation" or newer else 0)
                    for button,kind in (("sameCase","I"),("directionCase","E")):
                        page.locator("#"+button).click()
                        if not page.locator("#"+button).is_disabled():
                            assert page.locator("#cueComment").inner_text().startswith((kind+" 類 ·","Class "+kind+" ·"))
                        else:
                            assert not page.evaluate("k=>findCue(k)",kind)
                assert abs(100*result["hit"]/result["n"]-r["p"])<1.e-8
                checked += n
            assert page.locator("#mixture").is_visible()==(split=="confirmation")
            if split=="mixed":
                check_training(page,data["models"][m])
            if split=="replication":
                assert page.locator("#testDeltas .replica").count()==4
                assert not page.locator("#recipeControls button").count()
            if split=="confirmation":
                page.locator("#mixture").evaluate("x=>x.open=true")
            for language in ("zh-Hant","en"):
                if page.locator("html").get_attribute("lang")!=language:
                    page.locator("#language").click()
                if split=="mixed":
                    verify_criteria(page,data["models"][m],m)
                    verify_use(page,data["models"][m])
                for w in (1220,915,390,340):
                    page.set_viewport_size({"width":w,"height":1000})
                    assert page.evaluate("document.documentElement.scrollWidth")<=w
                    if m=="qwen" and w in (1220,340):
                        page.screenshot(path=BUILD/f"pairs-{split}-{language}-{w}.png",full_page=True)
                page.set_viewport_size({"width":1220,"height":1000})
                page.locator("#next").click()
                page.locator("#back").click()
                page.locator("#seed").select_option(str(len(data["seeds"])-1))
                page.locator("#layout").select_option("1")
                page.locator("#held").select_option("1")
                for target in ("0","3"):
                    page.locator("#target").select_option(target)
                    before = page.locator('[data-row="fixed"]').inner_text()
                    prev = page.locator("#previous").input_value()
                    page.locator("#swap").click()
                    assert page.locator("#previous").input_value()!=prev
                    assert page.locator('[data-row="fixed"]').inner_text()==before
                for target in data["models"][m]["readers"]:
                    if target=="fixed":
                        continue
                    page.locator("#reference").select_option(target)
                    counts = page.locator("#stats .tally")
                    assert counts.count()==(2 if target=="matched" or split=="confirmation" or newer else 3)
                    selected = counts.nth(0 if target=="matched" or split=="confirmation" or newer else 2)
                    printed = selected.locator("b").inner_text().splitlines()[0]
                    ci = data["models"][m]["ci"]["vs_"+target]
                    assert abs(float(printed)-ci[0])<=.00500001
                    if split=="confirmation":
                        verify_mix(page,data["models"][m],target)
                    if target not in ("matched","early00",data["models"][m].get("focus") or {"transfer":"frame","confirmation":"equal","fresh":"current"}[split]):
                        continue
                    for mode in ("rescue","miss"):
                        page.locator("#"+mode).click()
                        if page.locator("#"+mode).is_disabled():
                            assert not page.evaluate("want=>findCase(want)",mode=="rescue")
                        else:
                            for k in ("fixed",target):
                                hit = page.locator('[data-row="'+k+'"] td:last-child').get_attribute("class")=="good"
                                assert hit==((mode=="rescue")==(k=="fixed"))
                assert not errors,errors
    robustness(page,path)
    page.goto(path.as_uri()+"#knock-en")
    page.wait_for_function("()=>document.querySelector('#group').value==='10'")
    for m,prior in (("qwen",False),("dasheng",True)):
        page.locator("#"+m).click()
        assert page.locator("#group").input_value()=="10"
        assert page.locator("#prompt").inner_text()=="Can you hear knocking on a door?"
        result=page.evaluate("()=>cueTrial('cued',g,q,b,s,l)")
        assert result["kind"]=="I" and result["g"]==1 and result["now"]==1 and result["oracle"]==0
        assert all(x["value"]==prior for v in result["earlier"] for x in v)
        assert not errors,errors
    ctx.close()
    print("Verified",checked,"native option decisions over both models, English and Chinese on four widths.")


def check_training(page,record):
    spec=record["training"]
    assert spec["selected"]==record["focus"]
    assert page.locator("#recipeControls [data-recipe]").count()==7
    assert page.locator("#recipeControls [data-control]").count()==2
    page.locator("#notes").evaluate("x=>x.open=true")
    stamp=page.locator("#hash").text_content()
    assert record["sha"] in stamp and record["control_sha"] in stamp,stamp
    page.locator("#notes").evaluate("x=>x.open=false")
    assert page.locator("#recipeControls .lock").get_attribute("data-recipe")==record["focus"]
    before=page.locator("#testConclusion").inner_text()
    for key in sorted(spec["changes"]):
        page.locator('[data-recipe="'+key+'"]').click()
        assert page.locator("#reference").input_value()==page.locator("#cueWriter").input_value()==key
        assert page.locator("#recipeControls .on").get_attribute("aria-pressed")=="true"
        assert page.locator("#testConclusion").inner_text()==before
        vals=page.locator("#testDeltas .replica b").all_inner_texts()
        assert len(vals)==4
        metrics=[spec["changes"][key][k] for k in ("M","P")]+[record["ci"][p+key] for p in ("orig_","vs_")]
        for text,actual in zip(vals,metrics,strict=True):
            nums=text.replace("[","").replace("]","").replace(",","").split()
            assert len(nums)==3
            assert max(abs(float(a)-b) for a,b in zip(nums,actual))<.0050001
    for key in ("omit","blind"):
        page.locator('[data-control="'+key+'"]').click()
        assert page.locator("#reference").input_value()==key
        assert not page.locator("#cuePanel").is_visible()
        assert record["readers"][key]["m"]==record["readers"][key]["p"]
        vals=page.locator("#testDeltas .replica b").all_inner_texts()
        metrics=[spec["controls"][key][k] for k in ("M","P")]+[spec["refit"],record["ci"]["vs_"+key]]
        assert len(vals)==4
        for text,actual in zip(vals,metrics,strict=True):
            nums=text.replace("[","").replace("]","").replace(",","").split()
            assert len(nums)==3
            assert max(abs(float(a)-b) for a,b in zip(nums,actual))<.0050001
        prior=page.locator('[data-row="'+key+'"]').inner_text()
        page.locator("#swap").click()
        assert page.locator('[data-row="'+key+'"]').inner_text()==prior
    page.locator('[data-recipe="'+record["focus"]+'"]').click()
    assert page.locator("#cuePanel").is_visible()


def verify_criteria(page,model,m):
    page.locator("#criteria").evaluate("x=>x.open=true")
    path=HERE.parents[1]/"four_query/evidence/mix/results.json"
    raw=json.loads(path.read_text())["models"][m]["primary"]
    assert page.locator("#criteriaCards table").count()==3
    for name in ("policy","fixed_selected","fixed_zero"):
        z=raw["contrasts"][name]
        cells=page.locator(f'#criteriaCards [data-contrast="{name}"] tbody td:not(:first-child)')
        assert cells.count()==6
        texts=cells.all_text_contents()
        checks=[]
        for i,metric in enumerate(("M","P","level")):
            for j,method in enumerate(("groups",z["fit_scheme"])):
                if metric=="level" and method=="independent":
                    method="paired"
                v=z[metric][method][0]
                symbol,value=texts[2*i+j].split()
                assert abs(float(value.strip("%"))-v)<=.005001
                good=(v>=-5,v>0,v>50)[i]
                assert symbol==("✓" if good else "✗")
                assert cells.nth(2*i+j).get_attribute("class")==("good" if good else "bad")
                checks.append(good)
        assert all(checks)==raw["decisions"][name]==model["training"]["decisions"][name]


def verify_use(page,model):
    """Exercise the post hoc control at each share and recover pair scores independently."""
    page.locator("#usage").evaluate("x=>x.open=true")
    actual=page.evaluate(r"""()=>{
      const el=document.querySelector('#useRate');
      const set=i=>{el.value=i;el.dispatchEvent(new Event('input'))};
      const rows=Array.from({length:101},(_,i)=>{
        set(i);return [document.querySelector('#useValue').textContent,
          ...[...document.querySelectorAll('#useRows section')].map(section=>
            [section.dataset.unit,...[...section.querySelectorAll('b')].map(v=>v.textContent.replaceAll(',',''))])];
      });
      set(10);return rows;
    }""")
    arms=sorted(model["training"]["changes"])
    r=model["readers"]
    assert len(arms)==7
    for i,(label,*cards) in enumerate(actual):
        assert label==f"{i}%" and [c[0] for c in cards]==["pair","single"]
        for unit,recipe,gap,n,total,start in cards:
            u=model["usage"][unit]
            mean=u["means"]
            c=u["crossed"]
            name=arms[mean["best"][i]]
            assert float(recipe.strip("%"))==int(name[5:])*6.25
            assert abs(float(gap.split()[0])-mean["gap"][i])<=.005001
            assert int(n)==c["point_count"][i] and int(total)==c["range_count"][i]<=int(n)
            first=next((j for j,count in enumerate(c["range_count"]) if count>=19500),None)
            assert c["first_percent"]==first
            assert start in (("None","未達") if first is None else (f"{first}%",))
            if unit=="pair":
                candidates={k:((100-i)*r[k]["m"]+i*r[k]["p"])/100 for k in arms}
                assert abs(max(candidates.values())-candidates[name])<1.e-8
                assert abs(r["fixed"]["p"]-candidates[name]-mean["gap"][i])<1.e-8


def verify_mix(page,model,k):
    """Check every possible share and recover both separately estimated endpoints."""
    r=model["readers"]
    bands=model["mix"][k]["bands"]
    assert len(bands)==101
    for i,key in ((0,"orig_"),(100,"vs_")):
        assert max(abs(a-b) for a,b in zip(bands[i],model["ci"][key+k][1:],strict=True))<1.e-8
    cells=page.evaluate(r"""()=>{
      const box=document.getElementById('share');
      const read=i=>{box.value=i;box.dispatchEvent(new Event('input'))};
      const values=Array.from({length:101},(_,i)=>{
        read(i);return [document.getElementById('shareValue').textContent,
          ...[...document.querySelectorAll('#mixBars b')].map(b=>parseFloat(b.textContent)),
          ...document.getElementById('mixValue').textContent.match(/[+-]?[0-9]+\.[0-9]+/g).map(Number)];
      });
      read(50);return values;
    }""")
    f=r["fixed"]["p"]
    for i,(label,*estimates) in enumerate(cells):
        assert label==f"{i}%"
        u=((100-i)*r[k]["m"]+i*r[k]["p"])/100
        assert max(abs(a-b) for a,b in zip(estimates,(u,f,f-u,*bands[i]),strict=True))<=.005001


def robustness(page,path):
    """Cover all displayed fit counts, resampling laws, thresholds, languages and sensitivity sets."""
    page.goto(path.as_uri()+"#natural-zh")
    page.wait_for_function("()=>document.querySelector('#study').value==='natural'")
    assert page.locator('#humanGrid').is_visible() and not page.locator('#controlledGrid').is_visible()
    payload=json.loads(page.locator("#natural").text_content())
    assert page.evaluate("[4.925,-4.925,0.625,0,-0.0002].map(point)")==["+4.93","-4.93","+0.63","0.00","0.00"]
    root=HERE.parents[1]/"four_query/evidence/review"
    results=json.loads((root/"human.json").read_bytes())["models"]
    assert set(payload)==set(results)=={"qwen","dasheng"}
    for m,info in payload.items():
        page.locator("#"+m).click()
        law=json.loads((root/(m+"-six-law.json")).read_bytes())
        assert info["limits"]==[x["limits"][0] for x in law["by_alignment"]]
        assert len(info["limits"])==720 and law["passing"]=={"qwen":296,"dasheng":720}[m]
        assert info["paired"][1:]==law["paired"] and info["independent"][1:]==law["independent"]
        assert page.locator("#sweep i").count()==720
        plotted=info["fits"]
        assert [r["seed"] for r in plotted]==list(range(2009,2019))
        assert [r["seed"] for r in plotted if r["train"]<=50]==([2015] if m=="qwen" else [])
        for k in ("wide","lab"):
            mean=sum(r[k] for r in plotted)/len(plotted)
            assert abs(mean-results[m]["ten"]["standard"]["summary"][k]["P"]["mean"])<1.e-8
        target=results[m]["ten"]["standard"]["contrasts"]["original"]
        assert info["onlyExchanges"]==[target["mean"],*target["exchanges"]]
        for split in ("six","ten","sixteen","stress"):
            assert set(info["tests"][split])==set(results[m][split])
            for kind,z in results[m][split].items():
                c=z["contrasts"]["original"]
                assert info["tests"][split][kind]==[c["mean"],*c["independent"]]
        assert page.locator("#retryPanel").is_visible()==(m=="qwen")
        assert page.locator("#sizeChoice").is_visible()==(m=="qwen")
        if m=="qwen":
            stable=json.loads((root/"stability/results.json").read_bytes())["samples"]["thirty"]
            recorded=info["stability"]
            assert recorded["attempts"]==stable["timing"]["wide"]["attempts"]
            assert recorded["upper"]==100*stable["timing"]["wide"]["upper95"]
            for j,trace in enumerate(recorded["fits"]):
                assert trace["seed"]==4101+j
                assert trace["train"]==stable["training"]["wide"][j]["train"]
                for name in ("wide","lab"):
                    assert trace[name]==stable["original"]["per_fit"][name][j]
            assert len(recorded["fits"])==30
        for lang in ("zh-Hant","en"):
            if page.locator('html').get_attribute('lang')!=lang:
                page.locator('#language').click()
            if m=="qwen":
                page.locator("#sizeChoice [data-size='30']").click()
                assert page.locator("#fitRuns button").count()==30
                assert page.locator("#fitRuns .flag").count()==1
                assert "4124" in page.locator("#fitRuns .flag").inner_text()
                for j in (0,29,23):
                    page.locator("#fitRuns button").nth(j).click()
                    t=recorded["fits"][j]
                    assert str(t["seed"]) in page.locator("#fitTrace strong").inner_text()
                    assert page.locator("#fitTrace b").all_inner_texts()==page.evaluate(
                        "v=>v.map(fmt)",[t[k] for k in ("train","dev","wide","lab")])
                for split in ("stress","original"):
                    page.locator(f"#retryChoice [data-files='{split}']").click()
                    posted=page.locator("#retryValues strong").all_inner_texts()
                    for j,name in enumerate(("first","retry","shift")):
                        source=stable[split]["contrasts"]["original"][name]
                        expected=[source["mean"],*source["independent"]]
                        assert recorded[split][name]==expected
                        numbers=page.evaluate("a=>a.map(x=>point(x).replace('-','−'))",expected)
                        assert posted[j]==f"{numbers[0]} [{numbers[1]}, {numbers[2]}]"
                for width in (1220,915,650,545,390,340):
                    page.set_viewport_size(dict(width=width,height=1080))
                    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                    if width==1220:
                        page.screenshot(path=BUILD/f"pairs-retry-{lang}-{width}.png",full_page=True)
                page.set_viewport_size(dict(width=1220,height=1000))
                page.locator("#sizeChoice [data-size='10']").click()
            assert page.locator("#fitRuns button").count()==10
            for index in [*range(10),6]:
                selector=page.locator("#fitRuns button").nth(index)
                selector.click()
                assert selector.get_attribute("aria-pressed")=="true"
                rec=plotted[index]
                assert str(rec["seed"]) in page.locator("#fitTrace strong").inner_text()
                printed=page.locator("#fitTrace b").all_inner_texts()
                assert printed==page.evaluate("v=>v.map(fmt)",[rec[k] for k in ("train","dev","wide","lab")])
            for kind in ("both_layouts","novel_stems","intact","unanimous","standard"):
                page.locator("#methodChoice").select_option(kind)
                rows=([info["original"],info["paired"],info["independent"]] if kind=="standard"
                      else [info["tests"]["six"][kind]])
                rows+=[info["tests"][s][kind] for s in ("ten","sixteen")]
                for margin in (3,10,5):
                    button=page.locator(f"#tolerance [data-k='{margin}']")
                    button.click()
                    assert button.get_attribute("aria-pressed")=="true"
                    n=sum(v>=-margin for v in info["limits"])
                    assert page.locator("#passCount").inner_text()==f"{n} / 720"
                    bars=page.locator("#fieldPlot .measure")
                    assert bars.count()==len(rows)
                    passed=bars.evaluate_all("a=>a.map(v=>v.classList.contains('pass'))")
                    assert passed==[v[1]>=-margin for v in rows]
                    expect=page.evaluate("z=>z.map(t=>t.map(x=>point(x).replace('-','−')))",rows)
                    printed=page.locator("#fieldPlot .spaced span").all_inner_texts()
                    assert printed==[f"{val} [{left}, {right}]" for val,left,right in expect]
                if kind=="standard":
                    assert page.locator("#extraValues b").count()==5
                    for width in (1220,915,390,340):
                        page.set_viewport_size(dict(width=width,height=1080))
                        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                        if m=="qwen" and width in (1220,340):
                            page.screenshot(path=BUILD/f"pairs-natural-{lang}-{width}.png",full_page=True)
                    page.set_viewport_size(dict(width=1220,height=1000))
    page.locator("#study").select_option("confirmation")
    assert not page.locator("#humanGrid").is_visible() and page.locator("#controlledGrid").is_visible()
    print("Natural-recording intervals, all 720 pairings, four fit cohorts, five scoring rules and the separate 30-fit retry calculation verified.")


def listen(browser,path):
    ctx = browser.new_context(offline=True,viewport={"width":1220,"height":980})
    page = ctx.new_page()
    errors = []
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("request",lambda r:errors.append(r.url) if not r.url.startswith("file:") else None)
    page.goto(path.as_uri()+"#fresh")
    assert page.locator("audio").count()==2
    def pair():
        page.wait_for_function("()=>Array.from(document.querySelectorAll('audio')).every(x=>x.readyState>0)",timeout=12000)
        info = page.locator("audio").evaluate_all("a=>a.map(el=>[el.duration,el.currentSrc])")
        assert all(abs(v-10.25)<.001 and url.endswith(".wav") for v,url in info)
        assert info[0][1]!=info[1][1]
        return info
    before = pair()
    page.locator(".sample button").first.click()
    page.wait_for_function("()=>document.querySelector('audio').currentTime>5.27")
    page.locator(".sample button").last.click()
    page.wait_for_function("()=>document.querySelector('audio').paused && document.querySelectorAll('audio')[1].currentTime>5.27")
    page.locator("#swap").click()
    assert pair()==before
    page.locator("#target").select_option("0")
    assert pair()!=before
    page.locator(".sample button").first.click()
    page.wait_for_function("()=>document.querySelector('audio').currentTime>.02")
    assert page.locator("audio").first.evaluate("e=>e.currentTime")<4
    page.locator("#next").click()
    assert pair()!=before
    page.locator("#study").select_option("confirmation")
    assert all("/build/review/confirmation/mixtures/" in name for _,name in pair())
    for view in ("mixed","replication"):
        page.locator("#study").select_option(view)
        assert all("/build/mix/test/mixtures/" in name for _,name in pair())
    page.locator("#study").select_option("transfer")
    held = pair()
    assert all("/build/transfer/mixtures/" in name for _,name in held)
    page.locator("#study").select_option("fresh")
    assert pair()==before
    for w in (1220,340):
        page.set_viewport_size({"width":w,"height":980})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=BUILD/f"listen-{w}.png",full_page=True)
    assert not errors,errors
    ctx.close()
    print("Local audio playback, both time slots, pairing and navigation passed.")


def guide(browser,path):
    import pymupdf
    ctx = browser.new_context(offline=True,viewport={"width":1220,"height":950})
    page = ctx.new_page()
    errors = []
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("request",lambda r:errors.append(r.url) if not r.url.startswith(("file:","data:")) else None)
    page.goto(path.as_uri())
    assert "@@" not in page.content()
    links = page.locator("a").evaluate_all("a=>a.map(v=>v.getAttribute('href'))")
    assert {link.split("#")[0] for link in links}=={"four.html","report.pdf","../../../../docs/poster.pdf"}
    assert all((path.parent/name.split("#")[0]).is_file() for name in links)
    examples = [link for link in links if "#" in link]
    assert len(examples)==16
    assert {v.split("#")[1].split("-")[0] for v in examples}=={"knock","confirmation","mixture","natural","phone","cutlery","mixed","replication"}
    view = ctx.new_page()
    view.on("pageerror",lambda e:errors.append(str(e)))
    for link in examples:
        mark = link.split("#")[1]
        gain = mark.startswith("phone")
        view.goto((path.parent/"four.html").as_uri()+"#"+mark)
        view.wait_for_function("k=>document.documentElement.lang===(k.endsWith('-en')?'en':'zh-Hant')",arg=mark)
        key=mark.split("-")[0]
        if key in ("mixed","replication"):
            view.wait_for_function("k=>document.querySelector('#study').value===k",arg=key)
            assert view.locator("#trainPanel").is_visible()
            assert view.locator("#reference").input_value()==view.evaluate("()=>data.models[model].focus")
            continue
        if key in ("confirmation","natural"):
            view.wait_for_function("k=>document.querySelector('#study').value===k",arg=key)
            if key=="confirmation":
                view.wait_for_function("()=>document.querySelector('#reference').value==='cued'")
                assert view.locator("#cueWriter").input_value()=="cued"
            else:
                assert view.locator("#passCount").inner_text()=="296 / 720"
            continue
        if key=="mixture":
            view.wait_for_function("()=>document.querySelector('#mixture').open")
            assert view.locator("#reference").input_value()=="equal"
            assert view.locator("#share").is_visible()
            continue
        if key=="knock":
            view.wait_for_function("()=>document.querySelector('#group').value==='10'")
            assert view.locator("#cueWriter").input_value()=="cued"
            assert view.evaluate("()=>cueTrial('cued',g,q,b,s,l).kind")=="I"
            continue
        view.wait_for_function("mark=>document.querySelector('#group').value === (mark.startsWith('phone')?'78':'74')"
                               " && document.documentElement.lang === (mark.endsWith('-en')?'en':'zh-Hant')",arg=mark)
        assert view.locator('#target').input_value()==("2" if gain else "0")
        assert view.locator('#reference').input_value()=="frame"
        sound = "telephone" if gain else "cutlery"
        assert sound in view.locator("#target option:checked").inner_text()
        for name in ("frame","keys","values","fixed"):
            correct = gain==(name in ("values","fixed"))
            assert view.evaluate("""([name,correct])=>data.seeds.every((_,i)=>[0,1].every(j=>{
              const v=pairData(name,g,q,a,b,i,j);
              return v[0].value===correct && !v[1].value && v.every(z=>z.ok)===correct;
            }))""",[name,correct]),(mark,name)
    view.close()
    for lang in ("zh","en"):
        if lang=="en":
            page.locator("#switch").click()
        article = page.locator("article:visible")
        assert article.count()==1 and article.get_attribute("lang").startswith(lang)
        beats = article.locator(".beat")
        zh = lang=="zh"
        starts = [0,25,60,105,130,185,235,255,285] if zh else [0,20,55,95,125,175,215,240,265]
        assert beats.evaluate_all("a=>a.map(b=>+b.dataset.start)")==starts
        ticks = page.locator(".track i").evaluate_all("a=>a.map(e=>Math.round(parseFloat(e.style.left)*3))")
        assert ticks == starts[1:] + ([] if zh else [280])
        if zh:
            # Check the spoken text against the team's two-page master PDF.
            with pymupdf.open(HERE.parents[3]/"docs/talk-zh.pdf") as source:
                assert len(source)==2
                speech = beats.locator(".lines p:not(.point)").all_text_contents()
                transcript = "".join("".join(p.get_text().split()) for p in source)
                for paragraph in speech:
                    _, found, transcript = transcript.partition("".join(paragraph.split()))
                    assert found, paragraph
        assert [b.inner_text()[-2:] for b in article.locator(".loc").all()]==[
            "01","02","03","04","05","06","06","07","08"]
        assert [part.locator(".beat").count() for part in article.locator(".part").all()]==[3,2,4]
        _, example, methods, design, results, analysis, mixes, transfer, closing = beats.all()
        assert ("四下敲門聲" if zh else "Cued") in example.locator(".lines").text_content()
        assert all(v in methods.locator(".lines").text_content() for v in ("Cued","Fixed"))
        models = (results if zh else design).locator(".lines").text_content()
        assert all(v in models for v in ("Qwen2-Audio","MiDashengLM"))
        assert "72" in results.locator(".cue").text_content()
        assert "19" in analysis.locator(".cue").text_content()
        assert "9%" in mixes.locator(".cue").text_content()
        assert "Wide" in transfer.locator(".lines").text_content()
        for selector in (".lines", ".cue"):
            test = analysis.locator(selector).text_content()
            assert "Cued" in test and "Fixed" not in test
            takeaway = "先把聲音線索存好" if zh else "store audio first"
            assert takeaway in closing.locator(selector).text_content()
        assert article.locator(".qa section").count()==9
        for mode,visible in (("script",".lines"),("card",".cue"),("qa",".qa section")):
            tab = page.locator(f'[data-mode="{mode}"]')
            tab.click()
            assert tab.get_attribute("aria-pressed")=="true"
            assert article.locator(visible+":visible").count()==9
            assert article.locator(".beat:visible").count()==(0 if mode=="qa" else 9)
            for width in (320,390,768,1220):
                page.set_viewport_size({"width":width,"height":920})
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"),(lang,mode,width)
            out = BUILD/f"cue-{lang}-{mode}.pdf"
            page.pdf(path=str(out),prefer_css_page_size=True,print_background=True,tagged=True)
            with pymupdf.open(out) as doc:
                assert len(doc)==(2 if zh and mode=="script" else 1),(lang,mode,len(doc))
                text = "".join(p.get_text() for p in doc)
                assert "Multimodal AI Final Project" in text and "Group 29" in text and "\ufffd" not in text
                if mode=="qa":
                    assert all(v in text for v in ("+18.62","72.24%","72.86%","60.14%","75.11%"))
                else:
                    assert all(f"{t//60}:{t%60:02}" in text for t in starts)
                if zh and mode=="script":
                    assert "1:45" in doc[0].get_text() and "2:10" in doc[1].get_text()
                    assert "四下敲門聲" in "".join(doc[1].get_text().split())
                for sheet in doc:
                    box = sheet.rect
                    assert abs(box.width*25.4/72-210)<1 and abs(box.height*25.4/72-297)<1
                    assert all(box.contains(w[:4]) for w in sheet.get_text("words"))
                    for ref,_,kind,*_ in sheet.get_fonts():
                        if kind=="Type3":
                            # Chromium embeds CJK glyph outlines as PDF drawing programs.
                            assert "/CharProcs" in doc.xref_object(ref) and "/ToUnicode" in doc.xref_object(ref)
                        else:
                            assert doc.extract_font(ref)[3]
    # Advance only the browser's clock. A backgrounded tab must also catch up.
    page.clock.install(time="2026-12-22T05:00:00Z")
    page.clock.pause_at("2026-12-22T05:00:01Z")
    page.set_viewport_size({"width":390,"height":844})
    page.goto(path.as_uri()+"?lang=en&view=card")
    assert page.locator(".cue:visible").count()==9 and page.locator("#go").inner_text()=="Start"
    page.locator("#follow").check()
    page.locator("#go").click()
    def check_stage(seconds,left,beat):
        if seconds:
            page.clock.fast_forward(seconds*1000)
        assert page.locator("#remaining").inner_text()==left
        active = page.locator(".beat.live:visible")
        if beat is None:
            assert active.count()==0
        else:
            assert active.count()==1 and int(active.get_attribute("data-start"))==beat
            assert active.bounding_box()["y"]>=page.locator(".clock").bounding_box()["height"]-1
    check_stage(0,"5:00",0)
    check_stage(20,"4:40",20)
    page.locator("#go").click()
    assert page.locator("#go").inner_text()=="Resume"
    check_stage(12,"4:40",20)
    page.locator("#go").click()
    check_stage(35,"4:05",55)
    assert page.locator("#phase").inner_text()=="When to use the question · Sec. 03"
    check_stage(40,"3:25",95)
    page.locator("#switch").click()
    page.locator('[data-mode="script"]').click()
    check_stage(0,"3:25",60)
    check_stage(10,"3:15",105)
    check_stage(25,"2:50",130)
    check_stage(55,"1:55",185)
    assert page.locator("#phase").inner_text()=="首題怎麼影響追問 · 海報 06"
    check_stage(50,"1:05",235)
    check_stage(20,"0:45",255)
    check_stage(25,"0:20",255)
    assert page.locator("#phase").inner_text()=="陌生聲音與自然錄音 · 海報 07"
    page.locator("#switch").click()
    assert page.locator("#phase").inner_text()=="Buffer"
    page.locator("#switch").click()
    check_stage(5,"0:15",285)
    assert page.locator("#phase").inner_text()=="收尾 · 海報 08"
    check_stage(15,"0:00",None)
    assert page.locator("#go").inner_text()=="再練一次"
    page.locator("#go").click()
    check_stage(1,"4:59",0)
    page.locator("#reset").click()
    check_stage(3,"5:00",None)
    ctx.close()
    assert not errors,errors
    print("Seven A4 sheets, sixteen links and five-minute rehearsal controls passed offline.")


if __name__=="__main__":
    assert os.sched_getaffinity(0)<=set(range(4))
    BUILD.mkdir(exist_ok=True)
    with sync_playwright() as kit:
        browser = kit.chromium.launch(args=["--disable-gpu","--no-sandbox","--disable-dev-shm-usage"])
        if "--guide" not in sys.argv:
            exercise(browser,HERE/"four.html")
        guide(browser,HERE/"speaker.html")
        if "--listen" in sys.argv:
            listen(browser,BUILD/"listen.html")
        browser.close()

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
    assert set(cohorts)=={"fresh","transfer"}
    checked = 0
    for split,data in cohorts.items():
        assert data["groups"] and not any("audio" in g for g in data["groups"])
        page.locator("#study").select_option(split)
        assert not page.locator("audio").count()
        assert page.locator("#reference").input_value()==("matched" if split=="fresh" else "frame")
        for m in ("qwen","dasheng"):
            page.locator("#"+m).click()
            assert page.locator("#"+m).get_attribute("aria-pressed")=="true"
            for k,r in data["models"][m]["readers"].items():
                n = len(data["groups"])*r["n"]*32*(4 if k=="matched" else 1)
                assert len(r["letters"])==n and set(r["letters"])<={"A","B","="}
                result = page.evaluate("k=>totals(k)",k)
                assert result["n"]==n//(4 if k=="matched" else 1)
                assert abs(100*result["hit"]/result["n"]-r["p"])<1.e-8
                checked += n
            for language in ("zh-Hant","en"):
                if page.locator("html").get_attribute("lang")!=language:
                    page.locator("#language").click()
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
                    assert counts.count()==(2 if target=="matched" else 3)
                    selected = counts.nth(0 if target=="matched" else 2)
                    printed = selected.locator("b").inner_text().splitlines()[0]
                    ci = data["models"][m]["ci"]["vs_"+target]
                    assert abs(float(printed)-ci[0])<=.00500001
                    if target not in ("matched","frame" if split=="transfer" else "current"):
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
    ctx.close()
    print("Verified",checked,"native option decisions over both models, English and Chinese on four widths.")


def listen(browser,path):
    ctx = browser.new_context(offline=True,viewport={"width":1220,"height":980})
    page = ctx.new_page()
    errors = []
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("request",lambda r:errors.append(r.url) if not r.url.startswith("file:") else None)
    page.goto(path.as_uri())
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
    assert {link.split("#")[0] for link in links}=={"four.html","report.pdf","poster.pdf"}
    assert all((path.parent/name.split("#")[0]).is_file() for name in links)
    examples = [link for link in links if "#" in link]
    assert len(examples)==4
    view = ctx.new_page()
    view.on("pageerror",lambda e:errors.append(str(e)))
    for link in examples:
        mark = link.split("#")[1]
        gain = mark.startswith("phone")
        view.goto((path.parent/"four.html").as_uri()+"#"+mark)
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
        assert page.locator("article:visible").count()==1
        assert page.locator("article:visible").get_attribute("lang").startswith(lang)
        for width in (340,1220):
            page.set_viewport_size({"width":width,"height":980})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        out = BUILD/f"cue-{lang}.pdf"
        page.pdf(path=str(out),prefer_css_page_size=True,print_background=True)
        with pymupdf.open(out) as doc:
            assert len(doc)==1,(lang,len(doc))
            box = doc[0].rect
            assert abs(box.width*25.4/72-210)<1 and abs(box.height*25.4/72-297)<1
            assert "2:30" in doc[0].get_text() and "Multimodal AI Final Project" in doc[0].get_text()
            for ref,_,kind,*_ in doc[0].get_fonts():
                if kind=="Type3":
                    # Chromium emits CJK glyph outlines as PDF drawing programs.
                    assert "/CharProcs" in doc.xref_object(ref) and "/ToUnicode" in doc.xref_object(ref)
                else:
                    assert doc.extract_font(ref)[3]
    ctx.close()
    assert not errors,errors
    print("Both language guides print on one A4 page with self-contained glyphs.")


if __name__=="__main__":
    assert os.sched_getaffinity(0)<=set(range(4))
    BUILD.mkdir(exist_ok=True)
    with sync_playwright() as kit:
        browser = kit.chromium.launch(args=["--disable-gpu","--no-sandbox","--disable-dev-shm-usage"])
        exercise(browser,HERE/"four.html")
        guide(browser,HERE/"speaker.html")
        if "--listen" in sys.argv:
            listen(browser,BUILD/"listen.html")
        browser.close()

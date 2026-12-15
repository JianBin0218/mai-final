"""Exercise the extracted course demo on CPU. Also test the listening copy if supplied."""
from pathlib import Path
import os
import runpy
import sys
import tempfile
from zipfile import ZipFile
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
import pymupdf
from kit import PACK, HERE, STUDY, contents


def check(browser, local):
    name = PACK + ("-local" if local else "")
    expected = contents(local)
    out = HERE / "build"
    with tempfile.TemporaryDirectory(dir=out) as location:
        root = Path(location) / name
        with ZipFile(HERE / (name + ".zip")) as z:
            assert sorted(z.namelist()) == sorted(name + "/" + i for i in expected)
            z.extractall(location)
        for k, v in expected.items():
            assert (root / k).read_bytes() == v
        for pdf, n in [("report.pdf",17), ("poster.pdf",1)]:
            doc = pymupdf.open(root / pdf)
            assert len(doc) == n
            for page in doc:
                assert not any(link["kind"] == pymupdf.LINK_GOTOR for link in page.get_links())
                assert all(len(doc.extract_font(f[0])[3]) for f in page.get_fonts())
            if n == 1:
                box = doc[0].rect
                assert abs(box.width*25.4/72-841) < .05 and abs(box.height*25.4/72-1189) < .05
        if local:
            check_audio = runpy.run_path(str(STUDY / "check_listening.py"))["check"]
            check_audio.__globals__.update(url=(root / "START.html").as_uri(), build=out)
            for width in (1220, 340):
                check_audio(browser, width)
        errors = []
        context = browser.new_context(offline=True, viewport={"width":1280, "height":930})
        p = context.new_page()
        p.set_default_timeout(9000)
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("request", lambda r: errors.append(r.url[:120]) if urlsplit(r.url).scheme not in ("file", "data") else None)
        for file in expected:
            if not file.endswith(".html"):
                continue
            p.goto((root / file).as_uri())
            langs = "#switch" if file == "speaker.html" else ("#language" if file == "explorer.html" else "#lang")
            for lang in ("zh","en"):
                if lang == "en":
                    p.locator(langs).click()
                for w in (350, 1280):
                    p.set_viewport_size(dict(width=w,height=960))
                    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"),(name,file,w,lang)
                    links=p.locator('a[href]').evaluate_all("els=>els.map(x=>x.getAttribute('href'))")
                    for ref in links:
                        f = urlsplit(ref)
                        if not f.scheme and f.path:
                            assert f.path in expected, (file, f.path)
                if file == "speaker.html" and not local:
                    outpdf = out / ("cue-" + lang + ".pdf")
                    p.pdf(path=str(outpdf), prefer_css_page_size=True, print_background=True)
                    guide = pymupdf.open(outpdf)
                    assert len(guide) == 1, lang
                    box = guide[0].rect
                    assert abs(box.width*25.4/72 - 210) < 1 and abs(box.height*25.4/72 - 297) < 1
                if local and file == "START.html":
                    assert p.locator("#goto").get_attribute("href").split("#")[0] == "results.html"
            assert not errors, errors
        context.close()
        print(name, "offline screens, relative links, embedded fonts and page dimensions passed", flush=True)


if __name__ == "__main__":
    assert os.sched_getaffinity(0) <= set(range(4))
    with sync_playwright() as kit:
        app = kit.chromium.launch(args=["--disable-gpu","--no-sandbox","--disable-dev-shm-usage"])
        check(app, False)
        if "--local" in sys.argv:
            check(app, True)
        app.close()

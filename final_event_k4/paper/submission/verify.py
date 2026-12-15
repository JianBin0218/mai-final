"""Audit the rebuilt TeX and, with PyMuPDF, the actual pages and destinations."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
TITLE = "When to Bind a Question to Audio Memory"
AUTHOR = "Multimodal AI Final Project"
APPENDICES = ("protocol", "bounds", "records", "controls", "recovery", "resources", "people")
FIGURES = (1, 3, 4, 5, 13)
TABLES = (6, 7, 8, 11, 12, 14, 14, 15, 15, 16, 16, 17, 17)


def check_build(file):
    """Standard-library checks for machines with TeX alone."""
    assert file.read_bytes()[:5] == b"%PDF-"
    assert file.read_bytes().rstrip().endswith(b"%%EOF")
    log = file.with_suffix(".log").read_text(errors="replace")
    assert re.search(r"Output written on .* \(17 pages,", log)
    assert not re.search(r"Warning:|Overfull|Missing character|multiply defined|Rerun to get", log)
    assert "Warning--" not in file.with_suffix(".blg").read_text()
    aux = file.with_suffix(".aux").read_text()
    rows = re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{(\d+)\}", aux)
    refs = {key: (label, int(page)) for key, label, page in rows}
    assert len(refs) == len(rows)
    assert refs["sec:discussion"] == ("8", 8)
    for prefix, pages in [("fig:", FIGURES), ("tab:", TABLES)]:
        order = sorted((int(n), p) for k, (n, p) in refs.items() if k.startswith(prefix))
        assert order == list(enumerate(pages, 1)), (prefix, order)
    for i, key in enumerate(APPENDICES):
        assert refs["app:"+key] == (chr(65+i), 11+i)
    citations = set(re.findall(r"\\bibcite\{([^}]+)\}", aux))
    assert citations == {ref for item in re.findall(r"\\citation\{([^}]+)\}", aux)
                         for ref in item.split(",")}
    fls = file.with_suffix(".fls").read_text()
    assert all("INPUT ./"+src.name in fls for src in HERE.glob("*.tex") if src.name != "report.tex")
    assert "INPUT ../cvpr.sty" in fls
    for ext in (".pdf", ".jpg", ".png"):
        assert not any(line.startswith("INPUT ") and line.endswith(ext) for line in fls.splitlines())
    return citations


def inspect(file, citations):
    try:
        import pymupdf as pdf
    except ModuleNotFoundError:
        # The study's optional browser test environment can provide the same package.
        deps = HERE.parent / "study" / "build" / "browser-deps"
        if not (deps / "pymupdf").is_dir():
            raise
        sys.path.append(str(deps))
        import pymupdf as pdf
    with pdf.open(file) as doc:
        assert len(doc) == 17 and not doc.is_repaired and not doc.is_encrypted
        assert doc.metadata["title"] == TITLE and doc.metadata["author"] == AUTHOR
        first = " ".join(doc[0].get_text().split())
        assert TITLE in first and AUTHOR in first
        assert "References" in doc[8].get_text()
        outline = doc.get_toc()
        assert all(1 <= p <= len(doc) and title.strip() for _, title, p in outline)
        assert [p for level, _, p in outline if level == 1] == [1,2,2,3,4,5,6,8,9,*range(11,18)]
        dest = doc.resolve_names()
        assert {v[5:] for v in dest if v.startswith("cite.")} == citations
        assert sorted(v["page"]+1 for k,v in dest.items() if k.startswith("figure.caption.")) == list(FIGURES)
        assert sorted(v["page"]+1 for k,v in dest.items() if k.startswith("table.caption.")) == list(TABLES)
        assert sorted(v["page"]+1 for k,v in dest.items() if k.startswith("appendix.")) == list(range(11,18))
        fonts = {font[0] for page in doc for font in page.get_fonts()}
        for xref in fonts:
            name, _, kind, data = doc.extract_font(xref)
            assert xref and data and kind != "Type3", (name, kind)
        counts = Counter()
        targets = set()
        images = []
        for pg, page in enumerate(doc, 1):
            assert tuple(page.rect) == (0, 0, 612, 792)
            text = page.get_text()
            assert len(text) > 500 and "??" not in text and "\ufffd" not in text, pg
            assert text.rstrip().endswith("\n"+str(pg)), pg
            for word in page.get_text("words"):
                x, y, right, bottom = word[:4]
                assert 54 < x < right < 559 and 67 < y < bottom < 750, (pg, word)
            for link in page.get_links():
                assert page.rect.contains(link["from"]), (pg, link)
                if link["kind"] == pdf.LINK_URI:
                    assert link["uri"].startswith("https://") and pg in (9, 10)
                    counts["web"] += 1
                    continue
                assert link["kind"] in (pdf.LINK_NAMED, pdf.LINK_GOTO), (pg, link)
                if link.get("nameddest"):
                    key = link["nameddest"]
                    target = dest[key]
                    assert 0 <= target["page"] < len(doc) and 0 <= target["to"][1] <= 792
                    targets.add(key)
                else:
                    assert 0 <= link["page"] < len(doc)
                counts["internal"] += 1
            pix = page.get_pixmap(matrix=pdf.Matrix(1.5, 1.5), alpha=False)
            images.append(hashlib.sha256(pix.samples).hexdigest())
        assert len(set(images)) == len(doc)
        assert {"appendix."+x for x in "ABCDEFG"} <= targets
        assert counts["internal"] >= 70
        for xref in range(1, doc.xref_length()):
            obj = doc.xref_object(xref)
            assert all(k not in obj for k in ("/GoToR", "/Launch", "/JavaScript", "/EmbeddedFile"))
        for page, tokens in [(1, ("6.78%", "65.74%", "5.40%", "69.69%", "58.97", "57.05")),
                             (6, ("58.96", "64.28", "11.15", "51.69", "45.08")),
                             (7, ("1,857", "2,046", "528", "577", "48.62", "34.05", "62.21")),
                             (8, ("65.31", "83.13", "37.80", "48.17", "28.85", "45.16"))]:
            txt = doc[page-1].get_text()
            assert all(t in txt for t in tokens), (page, [t for t in tokens if t not in txt])
        print(f"{len(fonts)} embedded fonts, {len(outline)} bookmarks, {counts['internal']} internal links, "
              f"{counts['web']} HTTPS annotations. No dependency on another PDF.")
        return dict(pages=images, fonts=len(fonts), bookmarks=len(outline), links=dict(counts),
                    renderer=pdf.__version__)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that checks are enabled.")
    report = BUILD / "report.pdf"
    citations = check_build(report)
    print(f"8 main pages, 2 references pages, 7 appendix pages. {len(citations)} works, "
          "5 figures and 13 tables.")
    try:
        checks = inspect(report, citations)
    except ModuleNotFoundError as exc:
        if exc.name != "pymupdf" or "--strict" in sys.argv:
            raise
        checks = {}
        print("TeX checks passed. Install PyMuPDF and use strict for a rendered-page audit.")
    checks["sha256"] = hashlib.sha256(report.read_bytes()).hexdigest()
    (BUILD / "verified.json").write_text(json.dumps(checks, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()

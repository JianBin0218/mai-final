"""Assemble the course demo using the released PDF, poster and archived answers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "reuse"
REPORT = HERE.parent / "submission"
PACK = "audio-memory-demo"


def one(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"Unexpected template version at {old[:60]}")
    return src.replace(old, new)


def overview(private):
    page = (STUDY / "tour/start.html").read_text().replace("../", "")
    page = one(page, 'href="article.pdf">Article', 'href="report.pdf">Course paper')
    page = one(page, "tx('英文主文','Article')", "tx('17 頁論文','Course paper')")
    other = "START.html" if private else "speaker.html"
    page = one(page, 'href="reuse.pdf">Supplement', f'href="{other}">Guide')
    page = one(page, "tx('含附錄','Full paper')", "tx('聽音訊','Listen')" if private else "tx('講解卡','Talk guide')")
    return page.encode()


def explorer():
    page = (STUDY / "explorer.html").read_text()
    page = one(page, """href="article.pdf">'+tx('主文','Article')""",
               """href="report.pdf">'+tx('17 頁論文','Course paper')""")
    page = one(page, """href="reuse.pdf">'+tx('含附錄','With supplement')""",
               """href="START.html">'+tx('返回展示','Back to demo')""")
    # This gallery is for scores. Only the private listening page has audio.
    page = one(page, "</style>", """
    [data-play],#tailPlay,#here-audio,#swap-audio,#wordPlay,#wordSwap,.pair-play{display:none!important}
    </style>""")
    return page.encode()


def listening():
    page = (STUDY / "build/listening.html").read_text()
    page = one(page, "</header>", """</header>
    <div id="course-nav"><a id="goto" href="results.html">研究結果</a>
    <a id="manuscript" href="report.pdf">17 頁論文</a><a id="board" href="poster.pdf">海報</a>
    <a id="guide" href="speaker.html">講解卡</a></div>""")
    page = one(page, "</style>", """
    #course-nav{display:flex;gap:8px 20px;flex-wrap:wrap;margin:9px 0 13px}
    #course-nav a{font-size:.91rem;font-weight:650;color:#00685c;text-underline-offset:4px}
    </style>""")
    page = one(page, "set('lang',en?'中文':'English');", """
    set('lang',en?'中文':'English');
    set('goto',pick('研究結果','Study results'));
    set('manuscript',pick('17 頁論文','Course paper'));
    set('board',pick('海報','Poster'));
    set('guide',pick('講解卡','Talk guide'));
    document.getElementById('goto').href='results.html'+(en?'#lang=en':'');""")
    return page.encode()


def speaker():
    page = (HERE / "speaker.html").read_text()
    page = one(page, "../reuse/tour/start.html", "START.html")
    page = one(page, "../submission/report.pdf", "report.pdf")
    return one(page, "../reuse/poster.pdf", "poster.pdf").encode()


def contents(private):
    pdf = (REPORT / "report.pdf").read_bytes()
    assert hashlib.sha256(pdf).hexdigest() == json.loads((REPORT / "release.json").read_text())["report"]
    result = {"report.pdf": pdf, "poster.pdf": (STUDY / "poster.pdf").read_bytes(),
              "explorer.html": explorer(), "speaker.html": speaker()}
    if private:
        result["START.html"] = listening()
        result["results.html"] = overview(True)
    else:
        result["START.html"] = overview(False)
        assert all(b"data:audio/" not in b and b"UklGR" not in b[:12] for b in result.values())
    result["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(blob).hexdigest()}  {name}\n" for name,blob in sorted(result.items())).encode()
    return result


def build(private):
    name = PACK + ("-local" if private else "")
    root = HERE / "build" / name
    root.mkdir(parents=True, exist_ok=True)
    data = contents(private)
    file = HERE / (name + ".zip")
    temp = file.with_suffix(".part")
    with ZipFile(temp, "w") as z:
        for fname, blob in sorted(data.items()):
            member = ZipInfo(name + "/" + fname, (2026, 12, 15, 0, 0, 0))
            member.external_attr = 0o100644 << 16
            z.writestr(member, blob, compress_type=ZIP_DEFLATED, compresslevel=6)
            (root / fname).write_bytes(blob)
    with ZipFile(temp) as z:
        assert z.testzip() is None
        for fname, blob in data.items():
            assert z.read(name + "/" + fname) == blob
    temp.replace(file)
    print(file.name, file.stat().st_size, hashlib.sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Also build a private copy with local recordings.")
    args = parser.parse_args()
    build(False)
    if args.local:
        build(True)

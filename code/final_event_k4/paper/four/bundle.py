"""Course package. A full check also rebuilds the numerical results and display files offline."""
from pathlib import Path
import argparse
import json
import os
import re
import hashlib
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
BUILD = HERE/"build"
ROOT = HERE.parents[2]
Q = HERE.parents[1]/"four_query"
NAME = "audio-memory-four"
ZIP = HERE/(NAME+".zip")
DEMO = HERE/(NAME+"-demo.zip")
RECEIPT = HERE/"release.json"
MANIFEST = ROOT/"SHA256SUMS"
DOCS = ROOT.parent/"docs"
SESSION = ("poster.pdf", "poster.typ", "poster-qr.svg", "talk-zh.pdf", "talk-en.pdf",
           "talk-illustrated.pdf", "editable/script-editable.docx")
MEDIA = {"report.pdf": HERE/"report.pdf", "poster.pdf": DOCS/"poster.pdf",
         "four.html": HERE/"four.html", "speaker.html": HERE/"speaker.html"}


def sha(body):
    return hashlib.sha256(body).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def payload():
    """Use a positive list so untracked files can never enter the archive."""
    data = {"README.md": (HERE/"entry.md.in").read_bytes()}
    for name in SESSION:
        path = DOCS/name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Unexpected presentation input {name}")
        data["docs/"+name] = path.read_bytes()
    omitted = {ROOT/"README.md", HERE/"entry.md.in", HERE/"bundle.py"}
    for line in MANIFEST.read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT/name
        if (Path(name).is_absolute() or not re.fullmatch("[a-f0-9]{64}", expected) or not path.is_file() or
                path.resolve() != path or not path.is_relative_to(ROOT) or ".." in path.parts or
                "build" in path.parts or path.name == "LEARNING.md" or
                path.suffix.lower() in {".wav",".mp3",".ogg",".flac",".m4a",".bin",".npy",".safetensors"}):
            raise ValueError(f"Unexpected release input {name}")
        body = path.read_bytes()
        if sha(body) != expected:
            raise ValueError(f"Release input changed: {name}")
        if path in omitted:
            continue
        key = "code/"+name
        assert key not in data
        if path == HERE/"README.md":
            body = body.replace(b"](release.json)", b"](../../../../SHA256SUMS)")
        data[key] = body
    assert {k for k in data if k.endswith(".zip")} == {
        "code/final_event_k4/score_packs/"+model+".zip"
        for model in ("qwen","dasheng","meralion","voxtral")}
    for link in re.findall(r"\]\(([^)]+)\)", data["README.md"].decode()):
        assert link.split("#",1)[0] in data, link
    data["SHA256SUMS"] = "".join(f"{sha(body)}  {name}\n" for name,body in sorted(data.items())).encode()
    return data


def pack(out,content):
    with zipfile.ZipFile(out,"w") as z:
        for path,data in sorted(content.items()):
            item = zipfile.ZipInfo(NAME+"/"+path,(2026,12,22,0,0,0))
            item.create_system = 3
            item.external_attr = (0o100755 if path.endswith(".sh") else 0o100644)<<16
            z.writestr(item,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)


def demo(folder,prior,release,check):
    media = {name:path.read_bytes() for name,path in MEDIA.items()}
    # The compact demo places the poster next to the guide.
    media["speaker.html"] = media["speaker.html"].replace(b"../../../../docs/poster.pdf", b"poster.pdf")
    zipfile_path = DEMO if check else folder/DEMO.name
    if not check:
        pack(zipfile_path,media)
    with zipfile.ZipFile(zipfile_path) as z:
        assert sorted(z.namelist())==sorted(NAME+"/"+k for k in MEDIA)
        for name,body in media.items():
            assert body and z.read(NAME+"/"+name)==body
        guide = media["speaker.html"].decode()
        assert {url.split("#",1)[0] for url in re.findall(r'href="([^"]+)"',guide)} == set(MEDIA)-{"speaker.html"}
    info = dict(archive=DEMO.name,files=len(media),bytes=zipfile_path.stat().st_size,sha256=digest(zipfile_path))
    if not release:
        assert prior["demo"]==info
        assert prior["documents"]=={k:digest(path) for k,path in MEDIA.items()}
    if not check and DEMO.exists() and digest(DEMO) not in (prior.get("demo",{}).get("sha256"),info["sha256"]):
        raise SystemExit("A different demo ZIP already exists. No changes made.")
    return info


def check(out,content,folder,documents_only=False):
    prefix = NAME+"/"
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist())==len(content) and set(z.namelist())=={prefix+k for k in content}
        z.extractall(folder)
    root = folder/NAME
    for k,body in content.items():
        f = root/k
        assert f.is_file() and not f.is_symlink() and f.read_bytes()==body,k
    code = root/"code"
    q = Q.relative_to(ROOT)
    v = HERE.relative_to(ROOT)
    assert not any((code/k).exists() for k in [q/"build",v/"build",".venv","final_event_k4/cache/reuse"])
    env = os.environ.copy()
    for key in ("PYTHONHOME","PYTHONPATH","TEXINPUTS","BIBINPUTS","BSTINPUTS","TEXMFHOME","TEXMFVAR"):
        env.pop(key,None)
    env["PATH"] = str(Path(sys.executable).parent)+os.pathsep+env["PATH"]
    env["HOME"] = env["TMPDIR"] = str(folder)
    env["PYTHONNOUSERSITE"] = "1"
    commands = [ [sys.executable,"-B","restore_scores.py"],
                 [sys.executable,"-B",q/"test_cpu.py"],[sys.executable,"-B",q/"replay.py"],
                 [sys.executable,"-B",q/"width_replay.py"],[sys.executable,"-B",q/"transfer_replay.py"],
                 [sys.executable,"-B",q/"human.py"],[sys.executable,"-B",q/"merging.py"],
                 [sys.executable,"-B",q/"prediction_check.py"],
                 [sys.executable,"-B",q/"natural_sources.py","check"],
                 [sys.executable,"-B",q/"natural_score_test.py"],
                 [sys.executable,"-B",q/"natural_dev.py","check"],
                 [sys.executable,"-B",q/"natural_label.py","check"],
                 [sys.executable,"-B",q/"natural_lock.py","check"],
                 [sys.executable,"-B",q/"natural_replay.py"],
                 [sys.executable,"-B",q/"natural_verify.py"],
                 [sys.executable,"-B",q/"review_lock.py","check","controlled"],
                 [sys.executable,"-B",q/"review_lock.py","check","natural"],
                 [sys.executable,"-B",q/"review_budget.py","complete"],
                 [sys.executable,"-B",q/"review_witness.py"],
                 [sys.executable,"-B",q/"review_cues.py","complete"],
                 [sys.executable,"-B",q/"review_cue_test.py","--complete"],
                 [sys.executable,"-B",q/"review_region.py","--complete"],
                 [sys.executable,"-B",q/"review_human.py","complete"],
                 [sys.executable,"-B",q/"review_scope.py","complete"],
                 [sys.executable,"-B",q/"review_device.py","complete"],
                 [sys.executable,"-B",q/"review_human_test.py","--complete"],
                 [sys.executable,"-B",q/"review_exact.py","complete"],
                 [sys.executable,"-B",q/"review_report.py","check"],
                 [sys.executable,"-B",q/"review_stability.py","check"],
                 [sys.executable,"-B",q/"stability_scores.py","complete"],
                 [sys.executable,"-B",q/"stability_scores.py","audit"],
                 [sys.executable,"-B",q/"stability_report.py","check"],
                 [sys.executable,"-B",q/"mix_privacy.py","check"],
                 [sys.executable,"-B",q/"mix_lock.py","complete"],
                 [sys.executable,"-B",q/"mix_theory.py","check"],
                 [sys.executable,"-B",q/"mix_stats.py","check"],
                 [sys.executable,"-B",q/"mix_natural.py","check"],
                 [sys.executable,"-B",q/"mix_law.py","check"],
                 [sys.executable,"-B",q/"mix_test.py","--complete"],
                 [sys.executable,"-B",q/"mix_report.py","check"],
                 [sys.executable,"-B",q/"mix_between.py","check"],
                 [sys.executable,"-B",q/"mix_between_stats.py","check"],
                 [sys.executable,"-B",q/"mix_blind.py","check"],
                 [sys.executable,"-B",q/"mix_blind_stats.py","check"],
                 [sys.executable,"-B",q/"mix_use.py","check"],
                 ["bash",v/"build.sh","strict"],[sys.executable,"-B",v/"viewer.py"] ]
    rebuild = ("report.pdf","speaker.html","four.html")
    if documents_only:
        commands = [["bash",v/"build.sh","strict"]]
        rebuild = ("report.pdf","speaker.html")
    for name in rebuild:
        (code/v/name).unlink()
    for command in commands:
        print(" ".join(map(str,command)),flush=True)
        subprocess.run(command,cwd=code,env=env,check=True)
    for key,body in content.items():
        assert (root/key).read_bytes()==body,key
    return json.loads((code/v/"build/verified.json").read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--release",action="store_true",help="Build a local ZIP and record its clean verification")
    mode.add_argument("--refresh-display",action="store_true",
                      help="Check the document build and preserve every recorded research digest")
    mode.add_argument("--check",action="store_true",help="Audit the local ZIP and rebuild in a clean folder")
    mode.add_argument("--demo",action="store_true",help="Recreate only the four offline display files as a ZIP")
    args = p.parse_args()
    args.release = args.release or args.refresh_display
    if not __debug__:
        p.error("Enable Python assertions")
    os.chdir(ROOT)
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, allowed[:4])
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    BUILD.mkdir(exist_ok=True)
    prior = json.loads(RECEIPT.read_bytes()) if RECEIPT.exists() else {}
    if args.demo:
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            folder = Path(tmp)
            print(demo(folder,prior,False,False))
            os.replace(folder/DEMO.name,DEMO)
        return
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        folder = Path(tmp)
        content = payload()
        out = ZIP if args.check else folder/ZIP.name
        if not args.check:
            pack(out,content)
        info = dict(archive=ZIP.name,files=len(content),bytes=out.stat().st_size,sha256=digest(out),
                    documents={k:digest(path) for k,path in MEDIA.items()},results=digest(Q/"results.json"),
                    session={name:sha(content["docs/"+name]) for name in SESSION},
                    source_manifest=digest(MANIFEST),demo=demo(folder,prior,args.release,args.check),
                    width=digest(Q/"width.json"),transfer=digest(Q/"transfer.json"),
                    human=digest(Q/"human.json"),merging=digest(Q/"merging.json"),
                    post_hoc=digest(Q/"prediction_check.json"),
                    lock=digest(Q/"evidence/natural/lock.json"),natural=digest(Q/"evidence/natural/results.json"),
                    mixed={n:digest(Q/"evidence/mix"/(n+".json")) for n in
                           ("design","parents","waves","theory","qwen-choice","dasheng-choice",
                            "lock","results","natural","law","use","qwen-new","dasheng-new","qwen-original",
                            "dasheng-original","qwen-stress","dasheng-stress",
                            "between/design","between/lock","between/results","blind/design","blind/lock",
                            "blind/results","blind/qwen-new","blind/dasheng-new")},
                    followup={n:digest(Q/"evidence/review"/(n+".json")) for n in
                              ("lock-controlled","lock-natural","controlled","human","natural_cues","retrieval","budget",
                               "qwen-six-law","dasheng-six-law","witness","stability/design","stability/lock",
                               "stability/results","stability/original","stability/stress")})
        if not args.release:
            for key,value in info.items():
                assert prior[key]==value,key
        if args.refresh_display:
            for key in ("results","width","transfer","human","merging","post_hoc","lock","natural","mixed","followup"):
                assert info[key] == prior[key],key
            for name in ("report.pdf","four.html"):
                assert info["documents"][name] == prior["documents"][name],name
        if args.check or args.release:
            info["verified"] = check(out,content,folder,args.refresh_display)
            info["research_replayed"] = not args.refresh_display
        if args.refresh_display:
            assert info["verified"]["report"] == prior["verified"]["report"]
        if not args.check:
            if ZIP.exists() and digest(ZIP) not in (prior.get("sha256"),info["sha256"]):
                raise SystemExit("A different ZIP already exists. No changes made.")
            os.replace(out,ZIP)
            os.replace(folder/DEMO.name,DEMO)
            if args.release:
                target = folder/"release.json"
                target.write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
                os.replace(target,RECEIPT)
        print(info["files"],"files",info["bytes"],"bytes",info["sha256"])


if __name__=="__main__":
    main()

"""Assemble the course PDF and code without editing the sealed research archive."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
STUDY = HERE.parent / "reuse"
ROOT = HERE.parents[2]
SOURCE = HERE.relative_to(ROOT).as_posix()
FOLDER = "audio-memory-final"
ARCHIVE = HERE / (FOLDER + ".zip")
RECEIPT = HERE / "release.json"
ORIGINAL = "95afce5749887a34442f7157b5f662daa8bdfb5de5d9985c88b053807f59f163"
DOCUMENTS = ("report.tex", "opening.tex", "example.tex", "intervention.tex", "training_plot.tex",
             "reasoning.tex", "method.tex", "study.tex", "primary.tex", "findings.tex", "fresh.tex",
             "answers.tex", "implications.tex", "protocol.tex", "proofs.tex", "records.tex",
             "controls.tex", "recovery.tex", "resources.tex", "people.tex")
PROGRAMS = ("build.sh", "evidence.py", "verify.py")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(file):
    return json.loads(file.read_bytes())


def original(folder):
    proof = load(STUDY / "release.json")
    assert proof["sha256"] == ORIGINAL
    archive = STUDY / proof["archive"]
    if not archive.exists():
        # A clean checkout has the data and scripts, without the generated ZIP.
        archive = folder / archive.name
        package = runpy.run_path(str(STUDY / "package.py"))
        package["build_zip"](archive, package["files"]())
    assert digest(archive) == ORIGINAL
    with zipfile.ZipFile(archive) as source:
        assert len(source.infolist()) == proof["files"]
        result = {}
        for name in source.namelist():
            assert name.startswith("audio-memory-reuse/")
            key = name.split("/", 1)[1]
            assert key not in result and ".." not in Path(key).parts and not key.startswith("/")
            assert "LEARNING.md" not in key
            result[key] = source.read(name)
    assert result["SHA256SUMS"] == checksums(result)
    return result


def checksums(content):
    return "".join(f"{sha(v)}  {name}\n" for name, v in sorted(content.items())
                   if name != "SHA256SUMS").encode()


def payload(folder):
    old = original(folder)
    data = {"code/" + name: blob for name, blob in old.items()}
    for name in DOCUMENTS + PROGRAMS:
        key = f"code/{SOURCE}/{name}"
        assert key not in data
        data[key] = (HERE / name).read_bytes()
    data["report.pdf"] = (HERE / "report.pdf").read_bytes()
    data["README.md"] = (HERE / "entry.md.in").read_bytes()
    for url in re.findall(r"\]\(([^)]+)\)", data["README.md"].decode()):
        assert url in data, url
    data["SHA256SUMS"] = checksums(data)
    return data


def pack(path, content):
    with zipfile.ZipFile(path, "w") as z:
        for key, value in sorted(content.items()):
            item = zipfile.ZipInfo(FOLDER + "/" + key, (2026, 12, 15, 0, 0, 0))
            item.create_system = 3
            item.external_attr = (0o100755 if key.endswith(".sh") else 0o100644) << 16
            z.writestr(item, value, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def extract_and_rebuild(path, folder, content):
    """Compare every member, then rebuild without any of the local study caches."""
    with zipfile.ZipFile(path) as z:
        assert len(z.infolist()) == len(content)
        assert set(z.namelist()) == {FOLDER+"/"+k for k in content}
        z.extractall(folder)
    package = folder / FOLDER
    for key, blob in content.items():
        dest = package / key
        assert dest.is_file() and not dest.is_symlink() and dest.read_bytes() == blob, key
    out = package / "code" / SOURCE
    assert not (out / "report.pdf").exists() and not (out / "build").exists()
    assert not (package / "code/.venv").exists()
    assert not (package / "code/final_event_k4/cache/reuse").exists()
    env = os.environ.copy()
    for key in ("PYTHONHOME", "TEXINPUTS", "BIBINPUTS", "BSTINPUTS", "TEXMFHOME"):
        env.pop(key, None)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env["HOME"] = str(folder)
    env["PYTHONNOUSERSITE"] = "1"
    deps = HERE.parent / "study/build/browser-deps"
    if (deps / "pymupdf").is_dir():
        env["PYTHONPATH"] = str(deps)
    with (BUILD / "clean-paper.log").open("w") as log:
        child = subprocess.Popen(["taskset", "-c", "0-3", "bash", "build.sh", "strict"],
                                 cwd=out, stdout=log, stderr=subprocess.STDOUT, env=env)
        print(f"Clean rebuild pid={child.pid} cpu=0-3 gpu=none", flush=True)
        status = child.wait()
        print(f"Clean rebuild exit={status}", flush=True)
    if status:
        print((BUILD / "clean-paper.log").read_text()[-1500:])
        raise SystemExit(status)
    assert (out / "report.pdf").read_bytes() == content["report.pdf"], "Different PDF in clean build"
    checks = load(out / "build/verified.json")
    assert checks["sha256"] == sha(content["report.pdf"])
    assert len(checks["pages"]) == 17
    assert all((package / "code/final_event_k4" / name).read_bytes() == content["code/final_event_k4/"+name]
               for name in load(out / "build/sources.json"))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true",
                        help="Rebuild and audit the PDF in a temporary extraction before publishing a local manifest.")
    parser.add_argument("--check", action="store_true", help="Audit a local release and re-typeset it in isolation.")
    args = parser.parse_args()
    if args.check and args.release:
        parser.error("choose either --check or --release")
    if not __debug__:
        parser.error("run without -O")
    os.umask(0o077)
    os.sched_setaffinity(0, {0, 1, 2, 3})
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    os.chdir(ROOT)
    BUILD.mkdir(exist_ok=True)
    with (BUILD / ".lock").open("a") as lock, tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = Path(tmp)
        runpy.run_path(str(ROOT / "restore_scores.py"))["restore"]()
        data = payload(folder)
        previous = load(RECEIPT) if RECEIPT.exists() else {}
        out = folder / ARCHIVE.name
        if args.check:
            out = ARCHIVE
        else:
            pack(out, data)
        metadata = dict(archive=ARCHIVE.name, bytes=out.stat().st_size, files=len(data),
                        sha256=digest(out), report=sha(data["report.pdf"]), study_archive=ORIGINAL,
                        course_pages=17, main_pages=8, reference_pages=2, appendix_pages=7,
                        main_tables=3, appendix_tables=10, figures=5)
        if not args.release:
            assert all(previous[k] == v for k, v in metadata.items()), "Release content differs"
        if args.release or args.check:
            proof = extract_and_rebuild(out, folder, data)
            metadata["clean_build"] = proof
        if not args.check:
            if ARCHIVE.exists() and digest(ARCHIVE) not in {previous.get("sha256"), metadata["sha256"]}:
                raise SystemExit("Existing ZIP differs from the local release. No files changed.")
            os.replace(out, ARCHIVE)
            if args.release:
                temp = folder / "release.json"
                temp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
                os.replace(temp, RECEIPT)
        print(f"{metadata['files']} files, {metadata['bytes']} bytes")
        print(f"{metadata['sha256']}  {ARCHIVE.name}")


if __name__ == "__main__":
    main()

"""Create a portable distribution and test it in an isolated directory before publishing."""
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HOME = Path(__file__).resolve().parent
BUILD = HOME / "build"
ROOT = HOME.parents[1]
PROTOCOLS = (
    "query_transfer", "query_transfer/urban", "query_transfer/single_clip",
    "third_model", "third_model/readout", "confirm", "decision_axis", "axis_neutral",
    "answer_format", "model_panel", "repair",
)
INCLUDE = (
    "REPRODUCE.md", "PLAN.md", "memory.pdf", "memory.tex", "appendix.tex", "plot.tex",
    "example.tex", "focus.bib", "build.sh", "linked.py", "audit.py", "tables.py", "replay.py",
    "linked.csv", "seeds.csv", "linked.json", "evidence.json", "tensor_audit.json",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payload():
    content = {p: (HOME / p).read_bytes() for p in INCLUDE}
    for p in HOME.glob("*_rows.tex"):
        content[p.name] = p.read_bytes()
    for p in ("cvpr.sty", "ieeenat_fullname.bst"):
        content[p] = (HOME.parent / p).read_bytes()
    for name in [d + "/protocol.txt" for d in PROTOCOLS] + ["model_panel/exploratory_protocol.txt"]:
        content["protocols/" + name] = (ROOT / name).read_bytes()
    content["SHA256SUMS"] = "".join(f"{sha(content[p])}  {p}\n" for p in sorted(content)).encode()
    return content


def call(stage, args, folder, log):
    with (BUILD / f"bundle-{stage}.log").open("wb") as f:
        proc = subprocess.Popen(["taskset", "-c", "0-3", *args], cwd=folder, stdout=f, stderr=subprocess.STDOUT)
        print(f"{stage} pid={proc.pid} gpu=none cpus=0-3", file=log, end=" ", flush=True)
        result = proc.wait()
        print(f"exit={result}", file=log, flush=True)
    if result:
        raise RuntimeError(f"{stage} failed, see build/bundle-{stage}.log")


def test(contents, packed, work, log):
    with ZipFile(packed) as z:
        assert z.testzip() is None
        z.extractall(work)
    path = work / "audio-memory"
    call("hashes", ["sha256sum", "-c", "SHA256SUMS"], path, log)
    call("replay", [sys.executable, "-I", "replay.py"], path, log)
    for p in path.glob("*_rows.tex"):
        p.unlink()  # Only the temporary extracted copy is used for this test.
    call("render", [sys.executable, "-I", "tables.py"], path, log)
    for name in contents:
        if name.endswith("_rows.tex"):
            assert (path / name).read_bytes() == contents[name]
    (path / "memory.pdf").rename(path / "shipped.pdf")
    call("paper", ["bash", "build.sh"], path, log)
    for label in ("memory", "shipped"):
        call(label, ["gs", "-dSAFER", "-dNOPAUSE", "-dBATCH", "-q", "-r105",
                     "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", "-sDEVICE=png16m",
                     "-o", label + "-%d.png", label + ".pdf"], path, log)
    rebuilt = sorted(path.glob("memory-*.png"))
    originals = sorted(path.glob("shipped-*.png"))
    assert len(rebuilt) == len(originals) == 7
    for n, (p, q) in enumerate(zip(rebuilt, originals), 1):
        assert p.read_bytes() == q.read_bytes(), f"Rendered page {n} changed"
        print(f"page={n} raster_sha256={sha(p.read_bytes())}", file=log)


def main():
    if not __debug__:
        raise RuntimeError("Checks require Python assertions enabled")
    BUILD.mkdir(exist_ok=True)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      CUDA_VISIBLE_DEVICES="", TMPDIR=str(BUILD))
    with (BUILD / ".lock").open("a") as lock, tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = Path(tmp)
        archive = work / "memory-bundle.zip"
        contents = payload()
        with ZipFile(archive, "w") as z:
            for p in sorted(contents):
                info = ZipInfo("audio-memory/" + p, (2026, 12, 12, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                z.writestr(info, contents[p], compress_type=ZIP_DEFLATED, compresslevel=9)
        with (BUILD / "bundle-run.log").open("w") as log:
            test(contents, archive, work, log)
        assert contents == payload(), "Sources changed while the archive was being tested"
        archive.replace(HOME / archive.name)
        print(f"{len(contents)} files verified, all seven pages match the independent build.")
        print(sha((HOME / archive.name).read_bytes()), archive.name)


if __name__ == "__main__":
    main()

"""Wake on scoring and review publication, then verify paired results for all three readers."""
import ctypes
import os
import subprocess
import sys

from full_answers import HERE, MODELS, digest, read, write_fixed
from after_job import wait


def await_reviews():
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "inotify_init1")
    try:
        if libc.inotify_add_watch(fd, os.fsencode(HERE), 0x80) < 0:  # IN_MOVED_TO
            raise OSError(ctypes.get_errno(), str(HERE))
        expected = [HERE / (m + "_report.json") for m in MODELS]
        while not all(p.is_file() for p in expected):
            os.read(fd, 65536)
    finally:
        os.close(fd)


def main():
    name = "evidence-detail-full-grade"
    if wait(name, HERE.parents[1] / "tmp" / (name + ".exit")):
        raise RuntimeError("Full-answer grader failed")
    await_reviews()
    cohorts = read(HERE / "frozen.json")["cohorts"]
    result = {}
    for model in MODELS:
        for script in ("paired.py", "timing.py", "full_summary.py"):
            subprocess.run([sys.executable, str(HERE / script), model], check=True)
        outputs = {s: HERE / (model + "_" + s + ".json") for s in ("report", "paired", "timing", "full_summary")}
        paired, timing, full = (read(outputs[s]) for s in ("paired", "timing", "full_summary"))
        assert full["manual_sha"] == paired["reviewed_sha"] == digest(outputs["report"])
        assert full["grades_sha"] == digest(HERE / "full_grades.json") and timing["paired_sha"] == digest(outputs["paired"])
        groups = {}
        for cohort, keys in cohorts.items():
            graded = full["cohorts"][cohort]
            assert graded["all"]["keys"] == keys
            groups[cohort] = dict(n=len(keys), full_answer=graded["all"]["methods"]["fact/17"],
                paired_compatible=graded["determinate_both_compatible"]["methods"]["fact/17"],
                paired=paired["cohorts"][cohort])
        result[model] = dict(files={s: digest(p) for s,p in outputs.items()}, cohorts=groups)
    write_fixed(HERE / "three_model_results.json", dict(specification=digest(HERE / "frozen.json"), models=result))


if __name__ == "__main__":
    main()

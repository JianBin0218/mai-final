"""Run one reader at a time using the account's existing GPU lock."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys

K = Path("final_event_k4")
HERE = K / "four_query"
BUILD = HERE / "build"
LIB = K / "reuse"
sys.path.insert(0, str(LIB.resolve()))
import dispatch


def run(model, script, args):
    assert model in ("qwen", "dasheng") and script.isidentifier()
    target = HERE / (script + ".py")
    assert target.is_file()
    BUILD.mkdir(exist_ok=True)
    dispatch.B = BUILD
    torch_dir = LIB.resolve() / "build/cuda13"
    modern = (torch_dir / "torch").is_dir()
    pool = int(os.environ.get("REUSE_POOL_MIB", "29800"))
    (K / "tmp").mkdir(exist_ok=True)
    with (K / "tmp/panel-gpu.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        card = dispatch.choose(modern, pool + 3400)
        # Match the original development packets when an idle Blackwell card is available.
        if modern:
            cards = dispatch.query("gpu", ["index", "uuid", "name", "memory.free", "utilization.gpu"])
            card = next((c for c in cards if "Blackwell" in c["name"] and
                         int(c["memory.free"]) >= pool + 3400 and int(c["utilization.gpu"]) < 10), card)
        (BUILD / "waiting.json").unlink(missing_ok=True)
        env = dispatch.job_env(card["index"], model)
        deps = [str(torch_dir)] if modern else []
        deps.extend([str(LIB.resolve()), env.get("PYTHONPATH", "")])
        env.update(REUSE_POOL_MIB=str(pool), REUSE_GUARD=str(guard.fileno()),
                   REUSE_GPU_UUID=card["uuid"], PYTHONDONTWRITEBYTECODE="1",
                   TRITON_CACHE_DIR=str(BUILD.resolve() / "triton"),
                   CUDA_CACHE_PATH=str(BUILD.resolve() / "cuda"),
                   PYTHONPATH=os.pathsep.join(filter(None, deps)))
        if any(dispatch.own(c["pid"]) for c in dispatch.query("compute-apps", ["pid"])):
            raise RuntimeError("Another process on the account acquired a GPU")
        print(f'{model} GPU {card["index"]} {card["name"]}, free {card["memory.free"]} MiB', flush=True)
        return subprocess.run([sys.executable, "-u", str(target), model, *args], env=env,
                              pass_fds=(guard.fileno(),)).returncode


if __name__ == "__main__":
    assert __debug__ and os.sched_getaffinity(0) <= set(range(4))
    script, models, *args = sys.argv[1:]
    for model in models.split(","):
        status = run(model, script, args)
        if status:
            raise SystemExit(status)

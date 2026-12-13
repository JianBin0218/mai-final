import json
import sys
import time
from pathlib import Path

import torch

from rate_codec import make_native, reconstruct, with_length, length

BASE = Path("final_event_k4")
OUT = BASE / "native_rate"
STORE = BASE / "split_store"
sys.path.insert(0, str(STORE.resolve()))
from codec import pack, temporal_means

sys.path.insert(0, str((BASE / "repair").resolve()))
from experiment import configure, load_model, run
from relation import save


def dataset(cohort):
    return BASE / ("read_length" if cohort == "held" else "confirm")


def build(name, x, p, folder, cohort, clips):
    axis_path = BASE / "decision_axis" / name / "17/axis.pt"
    axis = torch.load(axis_path, map_location=x.device, weights_only=True)
    codes, orig = {}, {}
    old = (
        torch.load(STORE / "broad" / name / "17/records.pt", weights_only=True)
        if cohort == "broad"
        else {}
    )
    for c in clips:
        assert run.sha(Path(c["path"])) == c["sha256"]
        full = x.audio(c["path"])
        if old:
            fixed = old[c["id"]].to(x.device)
            header = fixed[0, 0]
        else:
            z = x.write(c["path"], [c["writer"]])[0]
            header = z.flatten().dot(axis["axis"]) - axis["threshold"]
            fixed = pack(temporal_means(full, 64), header, p)
        assert not fixed.flatten()[-2:].count_nonzero()
        codes[c["id"]] = make_native(full, header, p).cpu()
        orig[c["id"]] = with_length(fixed, len(full)).cpu()
    run.save(orig, folder / "fixed.pt")
    run.save(codes, folder / "native.pt")
    payload = dict(
        axis=run.sha(axis_path),
        basis=run.sha(STORE / name / "basis.pt"),
        protocol=run.sha(OUT / "protocol.txt"),
        manifest=run.sha(dataset(cohort) / "manifest.json"),
        fixed=run.sha(folder / "fixed.pt"),
        native=run.sha(folder / "native.pt"),
    )
    (folder / "write.json").write_text(json.dumps(payload, indent=2) + "\n")


def score(name, x, p, folder, cohort, clips):
    stamp = json.loads((folder / "write.json").read_text())
    assert stamp["basis"] == run.sha(STORE / name / "basis.pt") and stamp[
        "manifest"
    ] == run.sha(dataset(cohort) / "manifest.json")
    assert stamp["protocol"] == run.sha(OUT / "protocol.txt")
    assert all(stamp[k] == run.sha(folder / (k + ".pt")) for k in ("fixed", "native"))
    archives = {
        k: torch.load(folder / (k + ".pt"), weights_only=True)
        for k in ("fixed", "native")
    }

    def answer(rec, arm, prompts):
        # Transfer the host record and recover original length using its actual bytes.
        seq = reconstruct(rec.to(x.device), p, arm)
        return x.read([seq, seq], prompts)

    device = torch.cuda.get_device_name(0)
    # Synthetic records for shape/kernel warmup; no scoring or tuning on evaluation outputs.
    for n in (45, 290):
        fake = with_length(torch.zeros(4, len(p["center"]), dtype=torch.bfloat16), n)
        for a in ("fixed", "native", "stretch", "down"):
            answer(fake, a, ["Can you hear a sound?" + run.SUFFIX[o] for o in (0, 1)])
    out = []
    for i, c in enumerate(clips):
        cid = c["id"]
        prompts = [c["followup"] + run.SUFFIX[o] for o in (0, 1)]
        for prompt in prompts:
            x.template(prompt)
        arms = ["fixed", "native", "stretch", "down"]
        for arm in arms[i % 4 :] + arms[: i % 4]:
            rec = archives["fixed" if arm in ("fixed", "stretch") else "native"][cid]
            torch.cuda.synchronize()
            start = time.perf_counter()
            logits = answer(rec, arm, prompts)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - start) * 1000
            assert torch.isfinite(logits).all()
            n = length(rec)
            counts = 64 if arm in ("fixed", "stretch") else n
            rank = min(p["basis"].shape[1], (rec.numel() - 3) // counts)
            for o, (a, b) in enumerate(logits.tolist()):
                out.append(
                    dict(
                        group=c["group"],
                        id=cid,
                        old=c["old"],
                        new=c["new"],
                        layout=o,
                        arm=arm,
                        A=a,
                        B=b,
                        ms=ms,
                        source_frames=n,
                        archive_frames=counts,
                        rank=rank,
                        positions=n if arm in ("native", "stretch") else 64,
                    )
                )
    save(out, folder / "scores.csv")
    (folder / "read.json").write_text(
        json.dumps(
            dict(
                write=run.sha(folder / "write.json"),
                scores=run.sha(folder / "scores.csv"),
                device=device,
            ),
            indent=2,
        )
        + "\n"
    )


@torch.no_grad()
def main(name, stage):
    configure()
    x, _, _ = load_model(name)
    params = torch.load(
        STORE / name / "basis.pt", map_location=x.device, weights_only=True
    )
    for cohort in ("held", "broad"):
        ds = dataset(cohort)
        assert json.loads((ds / name / "gate.json").read_text())["passed"]
        clips = json.loads((ds / "manifest.json").read_text())["test"]
        folder = OUT / cohort / name
        folder.mkdir(exist_ok=True, parents=True)
        {"write": build, "read": score}[stage](name, x, params, folder, cohort, clips)
        print(cohort, name, stage, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Apply the original intervention to every remaining frozen writer checkpoint."""

import sys
import json
import torch
from transfer_panel import Writer, ROOT, PANEL, run


def sweep(name):
    assert name in {"salmonn", "phi", "voxtral", "granite", "ultravox", "gemma3n"}
    sys.path.insert(0, str((ROOT / "decision_axis").resolve()))
    from experiment_axis import configure, score_axis

    configure()
    if name == "gemma3n":
        from gemma_writer import GemmaWriter

        x = GemmaWriter()
    elif name == "phi":
        from run_phi import PhiExperiment

        x = PhiExperiment()
    else:
        x = Writer(name)
    source = ROOT / "cross_model" if name == "phi" else PANEL / name
    for seed in (17, 23, 41):
        path = source / str(seed) / "question.pt"
        ckpt = run.sha(path)
        assert (
            ckpt
            == json.loads((path.parent / "run.json").read_text())["training"][
                "checkpoint_sha256"
            ]
        )
        done = PANEL / "axis" / name / str(seed) / "audit.json"
        if done.exists():
            assert json.loads(done.read_text())["source"] == ckpt
            continue
        x.w.load_state_dict(torch.load(path, weights_only=True))
        score_axis(
            name,
            x,
            ckpt,
            output=PANEL / "axis",
            include_external=False,
            writer_seed=seed,
        )

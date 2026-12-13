"""Score literal event questions in the two independent quartet tests."""

import csv
from pathlib import Path
import json
import torch
from score import Native, ROOT, PANEL, digest


@torch.inference_mode()
def score(name):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    x = Native(name)
    manifest = ROOT / "query_transfer/manifest.json"
    sets = json.loads(manifest.read_text())
    frozen = {
        p: h
        for d in json.loads((ROOT / "waveform_sha256.json").read_text()).values()
        for p, h in d.items()
    }
    rows = []
    for domain in ("ESC", "DESED"):
        for item in sets[domain]:
            path = Path(item["path"])
            assert digest(path) == frozen[str(path)]
            for target, q in enumerate(item["stems"]):
                raw = x.logits(path, q + "\nAnswer with only Yes or No.")
                rows.append(
                    dict(
                        domain=domain,
                        group=item["group"],
                        path=str(path),
                        target=target,
                        truth=item["bits"][target],
                        other=item["bits"][1 - target],
                        yes=raw[2],
                        no=raw[3],
                    )
                )
    assert len(rows) == 512
    path = PANEL / name / "literal_test.csv"
    with path.with_suffix(".part").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".part").replace(path)
    (PANEL / name / "literal_test_audit.json").write_text(
        json.dumps(
            dict(
                model=name,
                revision=json.loads((PANEL / name / "files.json").read_text())[
                    "revision"
                ],
                rows=len(rows),
                manifest=digest(manifest),
                protocol=digest(PANEL / "diagnostics.txt"),
                scores=digest(path),
                ids=x.ids,
            ),
            indent=2,
        )
        + "\n"
    )

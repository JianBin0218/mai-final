"""Create an empty-fit replica from study code and frozen inputs, leaving saved runs intact."""

import argparse
import shutil
from pathlib import Path

STUDY = Path(__file__).resolve().parent
Q = STUDY / "query_transfer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination",
        type=Path,
        help="A new, nonexistent directory on the research volume",
    )
    dest = parser.parse_args().destination.resolve()
    if dest.exists() or STUDY in dest.parents or dest == STUDY:
        parser.error("choose a new directory outside the source study")
    # Root modules expose the original feature encoder, writer and native reader.
    base = STUDY.parent
    if (base / "transfer_dev_1202").is_dir():
        base = base / "transfer_dev_1202"
    modules = [
        "baseline.py",
        "prepare.py",
        "b2_mixtures.py",
        "b2_train.py",
        "b3_latent.py",
        "bottleneck.py",
    ]
    scripts = [
        "*.py",
        "*.sh",
        "protocol.txt",
        "requirements-study.txt",
        "cross_model/*.py",
        "cross_model/*.sh",
        "cross_model/*.txt",
        "cross_model/README.md",
        "clips.json",
        "groups.json",
        "split_exclusions.json",
        "audit.json",
        "waveform_sha256.json",
        "README.md",
    ]
    inputs = [
        "*.py",
        "*.sh",
        "*protocol.txt",
        "manifest.json",
        "provenance.json",
        "excluded_videos.json",
        "single_clip/*.py",
        "single_clip/protocol.txt",
        "urban/*.py",
        "urban/protocol.txt",
        "urban/sources.json",
        "urban/metadata.csv",
        "urban/manifest.json",
        "urban/excluded_parents.json",
        "polarity/*.py",
        "polarity/protocol.txt",
        "routing/*.py",
        "routing/protocol.txt",
        "replication/*.py",
        "replication/protocol.txt",
        "replication/manifest.json",
        "replication/sources.json",
    ]
    to_copy = [(base / name, Path(name)) for name in modules]
    for src, patterns in ((STUDY, scripts), (Q, inputs)):
        for pattern in patterns:
            for f in src.glob(pattern):
                to_copy.append((f, Path("final_event_k4") / f.relative_to(STUDY)))
    missing = [f for f, _ in to_copy if not f.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    dest.mkdir(parents=True)
    for f, relative in to_copy:
        out = dest / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out)
    print(
        f"Created {dest}. Set up its environment and restore audio there before training."
    )


if __name__ == "__main__":
    main()

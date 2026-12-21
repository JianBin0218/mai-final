"""Expand the frozen study's four score archives without replacing local scores."""
from pathlib import Path
import hashlib
import zipfile

ROOT = Path(__file__).resolve().parent
PACKS = {
    "dasheng": [
        "12f4d7bd36fd578f69bb0cbb36a4fb0be1b9e024db797f1a755d8a39e2dfc665",
        5842
    ],
    "qwen": [
        "16faf924c9d9f9ecd3fb16c47601d36989ea06a45eeb2b49593ffe26292d9268",
        5803
    ],
    "meralion": [
        "58562cbc24a9bd67992b25f23fe53328047a152e90833c7a4654127e2e163f5b",
        288
    ],
    "voxtral": [
        "78fc2d04dd0bf1a89376b81d8050048d647224799f3547c9bd4ee58a369e413f",
        288
    ]
}


def restore():
    created = 0
    for model, (digest, count) in PACKS.items():
        src = ROOT / "final_event_k4/score_packs" / (model + ".zip")
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {src}")
        with zipfile.ZipFile(src) as z:
            members = z.namelist()
            if len(members) != count or len(set(members)) != count:
                raise ValueError(f"Unexpected member list in {src}")
            for name in members:
                path = ROOT / name
                if not (name.startswith(f"final_event_k4/reuse/{model}/") and
                        name.endswith(".json.gz") and path.resolve() == path and ".." not in path.parts):
                    raise ValueError(f"Unexpected output path {name}")
                data = z.read(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with path.open("xb") as out:
                        out.write(data)
                    created += 1
                except FileExistsError:
                    if path.read_bytes() != data:
                        raise ValueError(f"Local file differs from the archive, kept {name}")
    print(f"Verified {sum(n for _, n in PACKS.values())} packed score files, restored {created}")


if __name__ == "__main__":
    restore()

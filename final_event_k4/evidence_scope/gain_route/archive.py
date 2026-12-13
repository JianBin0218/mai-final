"""Rejoin the sealed potential outcomes. Only Prompt objects reach the featurizer."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "waveform_control"))
from read_budget import HERE, OUT, CACHE, MODELS, read, digest, binary, analyze
from human_multitopic.screen import exclude, PRIOR


@dataclass(frozen=True)
class Prompt:
    question: str
    history: tuple[tuple[str, str], ...]


def hashed(s):
    return sha256(("replay-gain-v1/" + s).encode()).hexdigest()


def verify_holdout(videos):
    old = read(OUT / "human_multitopic/holdout.json")
    assert all(digest(Path(p)) == h for p, h in old["inputs"].items())
    screen = read(OUT / "human_multitopic/screen.json")
    assert all(digest(Path(p)) == h for p, h in screen["files"].items())
    used = exclude()
    assert len(used) == old["project_exposed_before_screens"] and videos <= used
    for group in ("multi_screen", "local", "targeted"):
        ids = set(old["panels"][group])
        assert not ids & used
        used.update(ids)
    assert len(used) == old["unique_ids_after_screens"] == 1201
    decoded = [x["video"] for path, n in old["media_counts"].items()
               for x in read(OUT / path)["clips"]]
    assert len(set(decoded)) == len(decoded) == old["unique_pcm"] == 769
    assert videos <= set(decoded) <= used
    return dict(excluded_sources=len(used), archived_unique_pcm=old["unique_pcm"],
                prior_lists=list(PRIOR), excluded_ids_sha256=hashed("/".join(sorted(used))))


def load():
    seal = read(HERE / "frozen.json")
    budget = read(HERE / "budget_full.json")
    report = read(HERE / "report.json")
    grades = read(HERE / "grades.json")
    assert budget["script"] == digest(HERE / "read_budget.py")
    assert budget["protocol"] == digest(HERE / "READ_BUDGET.md")
    assert budget["full_archive"] == digest(HERE / "report.json")
    assert report["grades"] == digest(HERE / "grades.json")
    assert grades["seal"] == digest(HERE / "frozen.json")
    assert all(digest(Path(p)) == h for p, h in seal["files"].items())
    assert digest(CACHE / "CAP.json") == seal["source"]
    src = read(CACHE / "CAP.json")
    mapping = read(CACHE / "dict_charades_mapping.json")
    keys = sorted(seal["rows"])
    meta = [seal["rows"][k] for k in keys]
    for name in ("video", "release", "wav_sha"):
        assert len({r[name] for r in meta}) == len(keys) == 186
    holdout = verify_holdout({r["video"] for r in meta})
    prompts, ids = [], []
    for k, r in zip(keys, meta):
        t = r["turn"]
        assert mapping[r["video"]] == r["release"] and k == f'{r["video"]}-{t}' and t > 0
        dialog = src[r["release"]]
        q = dialog[t]["question"]
        prompts.append(Prompt(q, tuple((v["question"], v["answer"]) for v in dialog[:t])))
        ids.append(dict(key=k, video=r["video"], release=r["release"], turn=t,
                        stratum=r["stratum"], binary=binary(q)))
    outcomes, history = [], {}
    for m, expected in zip(MODELS, [(24, 13), (2, 13), (20, 15)]):
        dep, fp, lit = OUT / m / "independent_outcomes.json", HERE / (m + ".json"), HERE / (m + "_literal_directions.json")
        ph, native, bits = map(read, (dep, fp, lit))
        assert budget["files"][m] == dict(native=digest(fp), outcomes=digest(dep), literal=digest(lit))
        assert bits["archive"] == grades["archives"][m] == digest(fp)
        assert bits["intent"] == report["linked_primary"][m] == digest(dep)
        assert native["seal"] == grades["seal"] and native["model"] == m
        assert set(ph["cases"]) == set(native["rows"]) == set(report["rows"][m]) == set(keys)
        rows = []
        for k, info in zip(keys, ids):
            v, r = ph["cases"][k], report["rows"][m][k]
            assert r["replicated"] and r["route_read"] == v["read"] and r["stratum"] == info["stratum"]
            row = dict(**info, reader=m, read=int(v["read"]), original=r["route_full"])
            for arm in ("aligned", "text"):
                a = r["arms"][arm]
                assert a["id"] == grades["links"][m][k][arm]
                assert a["full"] == int(grades["scores"][a["id"]]["label"] == "fully")
                assert a["ms"] == native["rows"][k]["arms"][arm]["ms"]
                row[arm], row["ms_" + arm] = a["full"], a["ms"]
            assert not row["read"] or row["original"] == row["aligned"]
            row["delta"] = row["aligned"] - row["text"]
            rows.append(row)
        assert tuple(sum(r["delta"] == z for r in rows) for z in (1, -1)) == expected
        # Same addition order as read_budget.run for the archived timing checksum.
        lookup = {r["key"]: r for r in rows}
        old = analyze([lookup[k] for k in ph["cases"]], True)
        assert old == budget["groups"][m]["all"]["matched"]
        history[m] = old
        outcomes.append(rows)
    assert all(len({r["read"] for r in rs}) == 1 for rs in zip(*outcomes))
    return prompts, ids, outcomes, history, holdout


if __name__ == "__main__":
    print(load()[3:])

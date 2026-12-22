"""Build a single A0 poster and five-minute scripts from the saved results.

No model calls, fitting or bootstraps. For the descriptive five-fit Cued
comparison use the already reported per-fit follow-up rates, omitting seed
17 exactly as in the retrospective peer review. Do not use Table 1's
six-fit mean in that plot.
"""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean
import json
import re

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
Q = HERE.parents[1] / "four_query"
# FSD50K group 10 (zero-based), clips 12 and 13 of the fresh set.
# The first slot is bit-identical. Show its middle 3.6 s and the middle
# 1.2 s of each second slot. Traces are sqrt(RMS), scaled per excerpt.
# The byte profiles contain heights only. No audio is needed to typeset.
PROFILES = (
    "000000000000000b426a81919a9895a3caafa35b5b5958534d514e474c45494ccbe17e3c3338565078fffd9a3d332c2c2924a967292326282422cfed4c34261e1c1c193ec8e5c5342a1d16120f0d67c2a333302c251d17120f7785381a16181b150a0a26746a24190e090908070a5c879dada4a29c8a927b875740332e3a2633231c161815121400000000000000",
    "00000000000029fd9d727456574e40362f2424232221e9af8f725f584e43362d261e2125f2a98f7359554c443e3223242124242cffd29d746c5e53483b342e211d110803000000000000",
    "00000000000000000000000000000000000000000000000000000003030303050707c2ffc28b644c37281f17100c08000000000000000000000000000000000000000000000000000000",
)


def read(name):
    return json.loads((Q / name).read_bytes())


def number(value, digits=1, signed=False):
    z = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    if z == 0:
        z = abs(z)
    return (("+" if signed and z > 0 else "") + str(z)).replace("-", "−")


def facts():
    study = read("evidence/mix/results.json")
    witness = read("evidence/review/witness.json")
    assert (witness["group_index"], witness["clips"], witness["cues"]) == (10, [2, 3], [2, 0, 1])
    assert witness["seeds"] == [17, 23, 41, 53, 67, 79]
    assert witness["truth"] == [[0, 1, 1, 0], [0, 1, 0, 1]]
    assert witness["stems"][2] == "Can you hear knocking on a door?"
    assert witness["decisions"]["qwen"][0][0] == [[1, 0], [0, 0], [0, 0]]
    assert witness["decisions"]["dasheng"][0][0] == [[1, 0], [1, 1], [1, 1]]
    assert witness["counts"] == {"dasheng": 10, "qwen": 8}
    first = (HERE.parent / "reuse/first_numbers.tex").read_text()
    tracking = read("prediction_check.json")["models"]
    natural = read("evidence/review/human.json")["models"]
    out = {}
    for m, short in (("qwen", "q"), ("dasheng", "d")):
        a = study["models"][m]
        base = a["primary"]
        assert base["seeds"] == witness["seeds"][1:]
        frac = a["choice"]["selected"]
        selected = base["levels"][f"early{frac:02d}"]
        fixed = base["levels"]["fixed"]
        assert fixed["M"]["mean"] == fixed["P"]["mean"]
        cued = a["cued"]["all"]
        prev = study["previous"][m]["all"]
        early = mean(cued["P"]["by_seed"][1:])
        assert len(cued["P"]["by_seed"]) == 6
        # Check the already-reviewed five-fit summary before printing it.
        assert number(early, 2) == ("30.47" if short == "q" else "65.23")
        values = {
            "lm": number(selected["P"]["mean"]),
            "mix": number(frac * 6.25, 0),
            "early": number(early),
            "fixed": number(fixed["P"]["mean"]),
            "diff": number(fixed["P"]["mean"] - early, 2, True),
            "bar": number(cued["gain_I"]["mean"]),
            "label": number(cued["gain_I"]["mean"], 1, True),
            "inv": number(cued["gain_I"]["mean"], 2, True),
            "gain": number(cued["gain"]["mean"], 2, True),
            "inv40": number(prev["gain_I"]["mean"], 2, True),
            "lo": number(cued["gain_I"]["paired"][0], 2),
            "hi": number(cued["gain_I"]["paired"][1], 2),
            "same": number(tracking[m]["first"]["oppose"]["agreement"]["mean"]),
            "lab": number(natural[m]["ten"]["standard"]["contrasts"]["original"]["mean"], 2, True),
            "orig": number(base["contrasts"]["fixed_zero"]["M"]["mean"], 2, True),
            "low": number(base["contrasts"]["fixed_zero"]["M"]["independent"][0], 2),
            "high": number(base["contrasts"]["fixed_zero"]["M"]["independent"][1], 2),
        }
        for mode in ("agree", "oppose"):
            token = "stat/first/" + m + "/" + mode + r"/S\endcsname{"
            assert first.count(token) == 1
            values[mode] = first.split(token)[1].split("}")[0].replace("-", "−")
        out.update({short + "_" + k: v for k, v in values.items()})
    lower = min(float(out[m+"_fixed"]) for m in ("q", "d"))
    assert int(lower) < lower
    out["floor"] = str(int(lower))
    return out


def profiles(paths):
    """Optional local provenance check using existing mixed recordings."""
    import hashlib
    import wave
    import numpy as np
    clips = read("evidence/mixtures.json")["groups"][10]["clips"][2:]
    arrays = []
    for clip in clips:
        path = paths / clip["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == clip["wave"]
        with wave.open(str(path)) as f:
            assert (f.getframerate(), f.getnchannels(), f.getnframes()) == (44100, 1, 452025)
            arrays.append(np.frombuffer(f.readframes(452025), "<i2").astype(float))
    assert np.array_equal(arrays[0][:220500], arrays[1][:220500])
    parts = [arrays[0][30870:189630]] + [row[315315:368235] for row in arrays]
    for part, bins, target in zip(parts, (142, 74, 74), PROFILES, strict=True):
        heights = np.array([np.mean(i * i)**.25 for i in np.array_split(part, bins)])
        assert np.rint(255 * heights / max(heights)).astype("uint8").tobytes().hex() == target


def poster():
    BUILD.mkdir(exist_ok=True)
    macros = []
    for k, v in facts().items():
        macros.append(r"\expandafter\def\csname talk/" + k + r"\endcsname{" + v + "}")
    for name, heights in zip(("Laugh", "Knock", "Clap"), PROFILES, strict=True):
        a = bytes.fromhex(heights)
        macros.append(r"\newcommand{\trace" + name + "}[4]{%")
        for i, h in enumerate(a):
            if h > 0:
                macros.append(r"\draw[#4,line width=0.88mm] "
                              r"({#1+#2*%.6f},{#3-%.3f})--++(0,%.3f);" %
                              ((i + .5) / len(a), h / 255 * 21.5, h / 255 * 43))
        macros.append("}")
    (BUILD / "session_numbers.tex").write_text("\n".join(macros) + "\n")


def guide(path):
    text = (HERE / "speaker.tpl").read_text()
    lookup = facts()
    for key in set(re.findall(r"@@(\w+)@@", text)):
        token = "@@" + key + "@@"
        assert text.count(token) % 2 == 0, key
        text = text.replace(token, lookup[key])
    assert "@@" not in text
    path.write_text(text)


if __name__ == "__main__":
    import sys
    poster()
    if "--profiles" in sys.argv:
        profiles(HERE.parents[2])
    if "--speaker" in sys.argv:
        guide(HERE / "speaker.html")

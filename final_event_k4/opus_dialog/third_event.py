"""An eighth question on a distinct co-occurring event, paired within a quartet."""

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("final_event_k4")
# Distinct concrete sound sources outside both fixed question vocabularies.
EVENTS = {
    "Piano": "a piano",
    "Telephone": "a telephone",
    "Bark": "a dog barking",
    "Train": "a train",
    "Guitar": "a guitar",
    "Clock": "a clock",
    "Shout": "someone shouting",
    "Sneeze": "someone sneezing",
    "Water_tap_and_faucet": "water from a tap",
    "Waves_and_surf": "ocean waves",
    "Hiss": "a hissing sound",
    "Squeak": "a squeaking sound",
    "Car": "a car",
    "Bus": "a bus",
    "Bird": "a bird",
    "Slam": "a slamming sound",
    "Explosion": "an explosion",
    "Crowd": "a crowd",
    "Bell": "a bell",
    "Ringtone": "a ringtone",
    "Gasp": "someone gasping",
    "Rail_transport": "a rail vehicle",
}
# Avoid close parent/child, synonyms and easily entailed referents for all three questions.
FAMILIES = [
    {"Car", "Bus", "Vehicle_horn_and_car_horn_and_honking", "Engine", "Motorcycle"},
    {"Bird", "Crow"},
    {"Church_bell", "Bell"},
    {"Piano", "Guitar", "Music", "Drum"},
    {"Shout", "Screaming", "Cheering"},
    {"Crowd", "Cheering", "Chatter", "Conversation", "Clapping"},
    {"Explosion", "Fireworks"},
    {"Breathing", "Gasp"},
    {"Water_tap_and_faucet", "Toilet_flush"},
    {"Slam", "Sliding_door"},
]


def main():
    clips = json.loads((ROOT / "opus_confirm/manifest.json").read_text())
    labels = {
        r["fname"]: set(r["labels"].split(","))
        for r in csv.DictReader((ROOT / "cache/opus_confirm/dev.csv").open())
    }
    groups = defaultdict(list)
    for c in clips:
        groups[c["group"]].append(c)
    rng = random.Random(20261221)
    counts = Counter()
    rows = {}
    for group, members in sorted(groups.items()):
        orig = {members[0]["wlabel"], members[0]["tlabel"]}
        banned = set.union(set(), *(s for s in FAMILIES if s & orig))
        options = []
        for label in sorted(EVENTS.keys() - banned - orig):
            yes = [c for c in members if label in labels[c["id"]]]
            no = [c for c in members if label not in labels[c["id"]]]
            if yes and no:
                options.append((counts[label], rng.random(), label, yes, no))
        if not options:
            continue
        _, _, label, yes, no = min(options)
        counts[label] += 1
        for bit, pool in [(1, yes), (0, no)]:
            c = rng.choice(pool)
            rows[c["id"]] = {
                "third": bit,
                "query": f"Can you hear {EVENTS[label]}?",
                "label": label,
                "group": group,
            }
    p = ROOT / "opus_dialog/third_event.json"
    body = json.dumps(rows, indent=2) + "\n"
    if p.exists():
        assert p.read_text() == body
    else:
        p.write_text(body)
    print(len(rows), "recordings in balanced third-event pairs", dict(counts))


if __name__ == "__main__":
    main()

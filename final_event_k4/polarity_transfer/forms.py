"""Domestic event wording and frozen text-only policy."""
import sys
from pathlib import Path

ROOT = Path("final_event_k4")
OUT = ROOT / "polarity_transfer"
CACHE = ROOT / "cache/polarity_transfer"
sys.path.insert(0, str((ROOT / "route_replication").resolve()))
from policy import NEGATIVE

NOUN = {
    "Alarm_bell_ringing": "an alarm or bell ringing", "Blender": "the sound of a blender",
    "Cat": "a cat meowing", "Dishes": "the clinking of dishes", "Dog": "a dog barking",
    "Electric_shaver_toothbrush": "an electric shaver or powered toothbrush",
    "Frying": "the sizzle of food frying", "Running_water": "the sound of running water",
    "Vacuum_cleaner": "the sound of a vacuum cleaner",
}


def polarity(query, semantic):
    allow = (semantic == "opposite") == bool(NEGATIVE.search(query))
    return semantic if allow else "audio"


def script(c, target, stems):
    def role(label):
        old = label == c["wlabel"]
        noun = NOUN[label]
        return [
            (stems[label], "same" if old else "audio", False),
            (f"Is {noun} audible at any point in this clip?", "same" if old else "audio", False),
            (f"Is this recording free of {noun}?", "opposite" if old else "audio", True),
            (f"Can you hear {noun}, even if it is not the loudest sound?", "same" if old else "audio", False),
            (f"Is {noun} missing throughout this recording?", "opposite" if old else "audio", True),
        ]
    source = c["wlabel"]
    old, new = role(source), role(target)
    ref_old = bool(c["index"] % 2)
    prev = old[1][0] if ref_old else new[0][0]
    ref = (f'The previous question was "{prev}" Is the sound asked about in that question absent throughout the recording?', "opposite" if ref_old else "audio", True)
    turns = [("exact",source,old[0]),("old_para",source,old[1]),("old_absent",source,old[2]),("new",target,new[0]),("new_para",target,new[1]),("new_absent",target,new[2]),("reference",source if ref_old else target,ref)]
    order = (0,2,3,1,6,4,5) if ref_old else (0,4,2,3,6,1,5)
    stress = [("old_incidental",source,old[3]),("new_incidental",target,new[3]),("old_missing",source,old[4]),("new_missing",target,new[4])]
    return [turns[i] for i in order] + stress

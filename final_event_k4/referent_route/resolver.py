"""CPU discourse tracker for binary sound-presence questions. Input is user-visible text."""
import csv
import re
from pathlib import Path

def norm(s):
    return " ".join(re.findall(r"[a-z0-9']+", s.lower().replace("’", "'").replace("-", " ")))

def pattern(s):
    return re.compile(r"\b(?:" + s + r")\b", re.I)

aliases = {
    'Bark':'barking|barks|dog', 'Meow':'meowing|meows|cat', 'Bird':'birds|birdsong',
    'Walk_and_footsteps':'footsteps|footfalls|walking', 'Engine':'engines|motor',
    'Cough':'coughing|coughs', 'Thunder':'thunderclaps?', 'Rain':'raining|rainfall',
    'Wind':'windy|gusts?', 'Laughter':'laughing|laughs?', 'Clapping':'claps?|claps of hands',
    'Dishes_and_pots_and_pans':'dishes|pans|cookware', 'Speech':'talking|speaking',
    'Vehicle_horn_and_car_horn_and_honking':'honking|car horn', 'Water_drops':'droplets',
    'Typing':'typing', 'Keys_jangling':'jangling keys', 'Shout':'shouting', 'Knock':'knocking',
    'Drum':'drums|drumming', 'Cheering':'cheers', 'Applause':'applauding',
    'Chatter':'chattering', 'Bell':'bells', 'Crackle':'crackling', 'Bus':'buses',
    'Singing':'sang', 'Frog':'frogs|croaking', 'Door':'doors', 'Sneeze':'sneezing',
    'Whispering':'whispers?', 'Motorcycle':'motorbike', 'Train':'trains',
    'Crying_and_sobbing':'crying|sobbing', 'Run':'running', 'Traffic_noise_and_roadway_noise':'traffic',
    'Keyboard_(musical)':'musical keyboard', 'Fireworks':'firecrackers', 'Guitar':'guitars'
}
vocab = Path("final_event_k4/cache/confirm/vocabulary.csv")
names = [r[1] for r in csv.reader(vocab.open())]
lexicon = []
for name in names:
    phrase = norm(name.replace("_", " ").split("(")[0])
    if phrase:
        lexicon.append((name,pattern(re.escape(phrase) + ("|" + aliases[name] if name in aliases else ""))))

first = pattern(r"first|original|initial|started with|started out|at the start|opening|began with|beginning|earlier of the two|before (?:that|this)")
second = pattern(r"second|latter|more recent|just introduced")
other = pattern(r"other (?:one|sound|thing|noise)|switch back|previous subject")
recent = pattern(r"it|its|that|this|those|them|one|same|again|still|the sound|the noise|any sign|anything at all")
negative = pattern(r"absent|missing|silent|silence|without|never|lacking|lack|nowhere|no sign|no trace|nothing|free of|rule (?:it|that|the .*?) out|inaudible|stays? out|entirely gone")
def explicit(q):
    hits = [(len(m.group()), m.start(), label) for label,rx in lexicon for m in rx.finditer(norm(q))]
    return max(hits)[2] if hits else None

def resolve(history, q):
    """Return input to router, selected ontology label, polarity and whether a rewrite fired."""
    mentions = []
    seen = []
    source = history[0][0]
    opening = explicit(source)
    def identify(s):
        e = explicit(s)
        if e: return e,False
        s=norm(s)
        if first.search(s): return opening,True
        if second.search(s): return (seen[1] if len(seen)>1 else None),True
        if other.search(s): return next((e for e in reversed(mentions) if e and e!=mentions[-1]),None),True
        if recent.search(s): return (mentions[-1] if mentions else None),True
        return None,False
    for question,_answer in history:
        e,_ = identify(question)
        mentions.append(e)
        if e and e not in seen: seen.append(e)
    event, dependent = identify(q)
    invert = bool(negative.search(norm(q)))
    if not dependent or not event: return q,event,invert,False
    if event==opening and not invert:
        return source,event,invert,True
    noun=event.replace("_"," ").split("(")[0].strip().lower()
    standalone = f"Is the sound of {noun} {'absent from' if invert else 'audible in'} the recording?"
    return standalone,event,invert,True

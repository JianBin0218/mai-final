"""Check that these questions give the same referents regardless of the model's binary replies."""
import csv
import json
import re
from pathlib import Path
from tracker import Tracker, words, rx
import resolver as old

D = Path("final_event_k4/topic_tracker")

def resolve_script(clip, reply):
    state = Tracker()
    state.observe(clip["writer"], reply)
    history = [(clip["writer"], reply)]
    rows = []
    for turn, q in enumerate(clip["turns"]):
        text = q["question"]
        # This is the only tracker branch that looks up a previous Yes/No.
        # If it fires, the text-only audit must use the measured histories instead.
        assert not rx(r'(?:said|answered) (?:yes|no) (?:to|about)', words(text))
        origin, found, event, neg, fired, kind = state.resolve(text)
        previous = old.resolve(history, text)[1]
        if q['context'] and q['role'] is not None:
            role = q['role']
            target = clip['labels'][role]
            rows.append(dict(group=clip['group'], size=len(clip['labels']), turn=turn,
                role='ABCD'[role], kind=q['kind'], query=text, original=int(previous==target),
                tracker=int(event==target), antecedent=int(found==clip['intro_turns'][role]),
                tracker_output=event, original_output=previous, gold=target, rule=kind))
        history.append((text, reply))
        state.observe(text, reply)
    return rows

def main():
    clips=json.loads((D/'manifest.json').read_text())
    rows=[]
    for clip in clips:
        if any(z['group']==clip['group'] for z in rows):continue
        truth=resolve_script(clip,True)
        assert truth==resolve_script(clip,False)
        rows.extend(truth)
    with (D/'script_referents.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for role in 'ABCD':
        z=[v for v in rows if v['role']==role]
        print(role,len(z),sum(v['original'] for v in z),sum(v['tracker'] for v in z),sum(v['antecedent'] for v in z))

if __name__=='__main__':main()

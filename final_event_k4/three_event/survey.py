"""Display language only; recording metadata and model outputs are never read."""
import json,sys
from pathlib import Path
D=Path('final_event_k4/three_event')
file=sys.argv[1]; start=int(sys.argv[2]);stop=int(sys.argv[3])
raw=json.loads((D/file).read_text())
for i in range(start,stop):
    if str(i) not in raw: continue
    r=raw[str(i)];print(i,r['labels'],r['plan'][3:])
    for j,c in enumerate(r['candidates']):
        print(j,' | '.join(x.strip() for x in c.strip().splitlines() if x.strip()))

"""Display remaining case packets with shared history once; omit model, automatic grade and final answers."""
from audit import build,sha256
import sys

bank,links,reviews,_=build()
keys=list(links.values())[0]
groups=sorted(keys,key=lambda k:sha256(("group/"+k).encode()).digest())
shown=0
for key in groups:
    ids={v[key] for v in links.values()}-reviews.keys()
    if not ids:continue
    ids=sorted(ids,key=lambda k:sha256(("mask/"+k).encode()).digest())
    base=bank[ids[0]]
    print("\n",base["question"]," | ",*[k[:16] for k in ids])
    for i,(q,h) in enumerate(base["original"]):
        vals=[bank[k]["actual"][i][1] for k in ids]
        print(q,"|",h,"|"," | ".join(vals))
    shown+=1
    if shown>=int(sys.argv[1]):break

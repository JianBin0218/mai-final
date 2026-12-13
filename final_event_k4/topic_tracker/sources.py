"""Balanced natural recordings: complete cubes for three topics and orthogonal fractions for four."""
import itertools,random,json,sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
D=Path('final_event_k4/topic_tracker')
R=D.parent
sys.path.insert(0,str((R/'three_event').resolve()))
from select_sources import sources,LEX,families
def select():
    ds=sources()
    prev=json.loads((R/'three_event/manifest.json').read_text())
    excluded=[{r[k] for r in prev} for k in ('id','uploader','sha256')]
    ids=sorted(k for k,v in ds.items() if k not in excluded[0] and v[1] not in excluded[1] and v[2] not in excluded[2])
    vocab=sorted(set(LEX))
    masks={l:0 for l in vocab}
    triples=set();quads=set()
    for j,k in enumerate(ids):
        labels=sorted(ds[k][0].intersection(vocab))
        for l in labels:masks[l]|=1<<j
        triples.update(itertools.combinations(labels,3))
        quads.update(itertools.combinations(labels,4))
    def compatible(ls):return not any(len(set(f).intersection(ls))>1 for f in families)
    triples=sorted(t for t in triples if compatible(t))
    # Every four-topic parity plan needs either an observed all-four or multiple observed triples.
    candidates=set(quads)
    for t in triples:
        for l in vocab:
            if l not in t:candidates.add(tuple(sorted((*t,l))))
    quads=sorted(t for t in candidates if compatible(t))
    rng=random.Random(640913);rng.shuffle(quads);rng.shuffle(triples)
    available=(1<<len(ids))-1
    counts=Counter()
    patterns=list(itertools.product((0,1),repeat=3))
    out=[];used=set();hashes=set();chosen=set()
    def pick(pool):
        while pool:
            bit=rng.randrange(pool.bit_length()); tail=pool>>bit
            k=bit+(tail&-tail).bit_length()-1 if tail else (pool&-pool).bit_length()-1
            yield k;pool &= ~(1<<k)
    for g in range(16):
        selected=False
        for size in ([4,3] if g%2==0 else [3,4]):
            candidates=quads if size==4 else triples
            for labels in sorted(candidates,key=lambda x:sum(counts[l] for l in x)):
                if labels in chosen:continue
                bits=[masks[l] for l in labels]
                cells=[available]
                for b in bits[:3]:cells=[y for x in cells for y in (x&~b,x&b)]
                if not all(cells):continue
                plans=[(None,cells)]
                if size==4:
                    plans=[]
                    for linear in (7,3,5,6):
                        for offset in (0,1):
                            d=[((j&linear).bit_count()%2)^offset for j in range(8)]
                            parts=[c&(bits[3] if v else ~bits[3]) for c,v in zip(cells,d)]
                            if all(parts):plans.append((d,parts))
                for d,parts in plans:
                    batch={};us=set();hs=set()
                    for j in sorted(range(8),key=lambda a:parts[a].bit_count()):
                        for v in pick(parts[j]):
                            k=ids[v];_,u,h,*_=ds[k]
                            if u not in us and h not in hs:
                                batch[j]=v;us.add(u);hs.add(h);break
                    if len(batch)==8:
                        selected=True;break
                if selected:break
            if selected:break
        if not selected:break
        order=list(range(size));rng.shuffle(order);chosen.add(labels);counts.update(labels)
        for v in batch.values():
            k=ids[v];ls,u,h,sp,sec=ds[k]
            new=[labels[j] for j in order]
            path=R/('cache/opus_confirm' if sp=='dev' else 'cache/confirm')/'audio'/(k+'.wav')
            out.append(dict(id=k,uploader=u,sha256=h,subset=sp,group=g,path=str(path),labels=new,bits=[int(l in ls) for l in new]))
        used.update(us);hashes.update(hs)
        for v,k in enumerate(ids):
            if ds[k][1] in us or ds[k][2] in hs:available &= ~(1<<v)
    return out
if __name__=='__main__':
    p=D/'pool.json'
    if not p.exists():p.write_text(json.dumps(select(),indent=2)+'\n')
    rows=json.loads(p.read_text())
    print(len(rows),[c['labels'] for c in rows[::8]],flush=True)
    sys.path.insert(0,str((R/'opus_confirm').resolve()))
    from prepare_study import download
    from prepare import get_audio
    with ThreadPoolExecutor(3) as ex:list(ex.map(lambda c:(download if c['subset']=='dev' else get_audio)(c),rows))

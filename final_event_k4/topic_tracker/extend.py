"""Additional natural 4-topic groups: balance each event and cover all four cells of each event pair."""
import itertools,json,random,sys
from collections import Counter
from sources import D,R,LEX,families,sources
from concurrent.futures import ThreadPoolExecutor
def extend(base):
    ds=sources();prev=base+json.loads((R/'three_event/manifest.json').read_text())
    used={r['uploader'] for r in prev};hs={r['sha256'] for r in prev};bans={r['id'] for r in prev}
    ids=sorted(k for k,v in ds.items() if k not in bans and v[1] not in used and v[2] not in hs)
    masks={l:0 for l in LEX}
    pairs=set();rng=random.Random(8041);counts=Counter(l for r in base[::8] for l in r['labels'])
    for j,k in enumerate(ids):
        labs=sorted(ds[k][0].intersection(LEX))
        for l in labs:masks[l]|=1<<j
        pairs.update(itertools.combinations(labs,2))
    pairs=sorted(pairs)
    candidates=set()
    for a,b in itertools.combinations(pairs,2):
        t=set(a+b)
        if len(t)==4 and not any(len(t.intersection(f))>1 for f in families):candidates.add(tuple(sorted(t)))
    candidates=sorted(candidates);rng.shuffle(candidates)
    available=(1<<len(ids))-1;result=list(base)
    taken=set()
    # Prefer varied truth patterns; no duplicate recording, hash or uploader is allowed.
    for g in range(len(base)//8,18):
        found=False
        for topics in sorted(candidates,key=lambda t:sum(counts[l] for l in t)):
            if topics in taken:continue
            cells=[available]
            for l in topics:cells=[y for x in cells for y in (x&~masks[l],x&masks[l])]
            viable=[j for j in range(8) if cells[j] and cells[15-j]]
            if len(viable)<3:continue
            plans=list(itertools.combinations(viable,4))
            plans+=list(k+(dup,) for k in itertools.combinations(viable,3) for dup in k)
            for p in plans:
                rows=list(p)+[15-j for j in p]
                if any(len({((j>>a)&1,(j>>b)&1) for j in rows})!=4 for a,b in itertools.combinations(range(4),2)):continue
                batch=[];users=set();seen=set()
                for cell in sorted(rows,key=lambda j:cells[j].bit_count()):
                    v=cells[cell]
                    while v:
                        low=v&-v;ix=low.bit_length()-1;v-=low
                        k=ids[ix];ls,u,h,sp,_=ds[k]
                        if u not in users and h not in seen:
                            users.add(u);seen.add(h);batch.append(k);break
                if len(batch)==8:found=True;break
            if found:break
        if not found:break
        labs=list(topics);rng.shuffle(labs);taken.add(topics);counts.update(labs)
        rng.shuffle(batch)
        for k in batch:
            ls,u,h,sp,_=ds[k];path=R/('cache/opus_confirm' if sp=='dev' else 'cache/confirm')/'audio'/(k+'.wav')
            result.append(dict(id=k,uploader=u,sha256=h,subset=sp,group=g,path=str(path),labels=labs,bits=[int(l in ls) for l in labs]))
        for j,k in enumerate(ids):
            if ds[k][1] in users or ds[k][2] in seen:available &= ~(1<<j)
    return result
if __name__=='__main__':
    rows=extend(json.loads((D/'cube_pool.json').read_text()))
    (D/'pool.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('n',len(rows),[c['labels'] for c in rows[::8]],flush=True)
    sys.path.insert(0,str((R/'opus_confirm').resolve()))
    from prepare_study import download
    from prepare import get_audio
    with ThreadPoolExecutor(3) as ex:list(ex.map(lambda c:(download if c['subset']=='dev' else get_audio)(c),rows))

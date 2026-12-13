import csv,hashlib,itertools,json,random,re,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
D=Path('final_event_k4/three_event');R=D.parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def immutable(p,obj):
    if p.exists():assert read(p)==obj,p
    else:
        t=p.with_suffix('.part');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)

def numbered(body):
    lines=[]
    for line in body.strip().splitlines():
        m=re.match(r'^\s*(?:\*\*)?(\d+)[.)](?:\*\*)?\s*(.*?)\s*$',line)
        if m:
            assert int(m[1])==len(lines)+1
            lines.append(m[2].strip('*"“” '))
    return lines

def main():
    clips=read(D/'pool.json')
    authors=read(D/'author_gemma.json');review=read(D/'language_review.json')
    assert len(authors)==len(review)==20
    llama=read(D/'author_raw.json'); masked=read(D/'author_references.json')
    rng=random.Random(659231)
    flips={g:rng.randrange(2) for g in range(20)}
    for c in clips:
        k=str(c['group']);doc=review[k]
        style='reference' if (sum(c['bits'])%2)^flips[c['group']] else 'descriptive'
        c['style']=style
        prefix=doc['intro']
        initial=numbered((llama if prefix[0]=='L' else authors)[k]['candidates'][int(prefix[1:])])[:3]
        # The second candidate in group 13 adds an unlabelled speaker-action condition.
        # Use another unedited introduction to the identical event from the same blind author.
        if k=='13':initial[1]=numbered(llama['3']['candidates'][1])[1]
        suffix=doc[style]
        bank=masked if style=='reference' else authors
        follows=numbered(bank[k]['candidates'][suffix['candidate']])
        if style=='descriptive':follows=follows[3:]
        qs=initial+follows
        tags=['A+','B+','C+']+suffix['tags'].split()
        assert len(qs)==len(tags)==7 and all(q and '?' in q for q in qs),(k,style,qs)
        c['writer']=qs[0];c['turns']=[]
        for tag,q in zip(tags[1:],qs[1:]):
            dependent=int(tag.endswith('@'))
            if tag.startswith('?'): role=None;negative=None
            else:
                assert re.fullmatch('[ABC][+-]@?',tag),tag
                role='ABC'.index(tag[0]);negative=int(tag[1]=='-')
            c['turns'].append(dict(question=q,role=role,invert=negative,context=dependent))
        assert c['turns'][0]['role']==1 and c['turns'][1]['role']==2
    for g in range(20):
        rows=[c for c in clips if c['group']==g]
        assert {tuple(c['bits']) for c in rows}==set(itertools.product((0,1),repeat=3))
        assert len({c['writer'] for c in rows})==1
    prior=[]
    for fold in ('confirm','read_length','split_store','opus_confirm','route_replication','adaptive_route','natural_dialog','referent_route'):
        z=read(R/fold/'manifest.json');prior+=z if isinstance(z,list) else z['dev']+z['test']
    for key in ('id','sha256','uploader'):
        vals={c[key] for c in clips}
        assert len(vals)==len(clips) and vals.isdisjoint(c[key] for c in prior)
    assert all(sha(Path(c['path']))==c['sha256'] for c in clips)
    immutable(D/'manifest.json',clips)
    sys.path.insert(0,str((R/'opus_confirm').resolve()))
    from encode import encode
    if not (D/'streams.json').exists():
        with ThreadPoolExecutor(3) as ex:immutable(D/'streams.json',dict(ex.map(encode,clips)))
    old=read(R/'referent_route/frozen.json')
    paths=[D/f for f in ('manifest.json','pool.json','protocol.txt','score.py','streams.json','author.py','author_gemma.py','author_inputs.json','author_gemma.json','author_raw.json','author_refs.py','author_references.json','language_review.json','select_sources.py','freeze.py')]+[R/'referent_route/resolver.py',R/'adaptive_route/routing.py',R/'adaptive_route/weights.json',R/'cache/confirm/vocabulary.csv',R/'natural_dialog/score.py',R/'natural_dialog/common.py',R/'opus_dialog/evaluate.py',R/'model_panel/gemma3n/files.json']
    hashes={str(p):sha(p) for p in paths}
    assert all(old[p]==hashes[p] for p in old.keys()&hashes.keys())
    immutable(D/'frozen.json',hashes)
    print('Sealed',len(clips),'recordings and',sum(len(c['turns']) for c in clips),'positions.')
if __name__=='__main__':main()

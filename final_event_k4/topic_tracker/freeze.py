from concurrent.futures import ThreadPoolExecutor
import hashlib,itertools,json,sys
from pathlib import Path
from language import D,draft
R=D.parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def seal(p,obj):
    if p.exists():assert read(p)==obj,p
    else:
        t=p.with_suffix('.part');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
def build():
    docs=read(D/'author_raw.json');clips=read(D/'pool.json')
    alt=read(D/'alternates.json')
    lang={}
    for ln in (D/'review.tsv').read_text().splitlines():
        if not ln.strip() or ln.startswith('#'):continue
        g,*cols=ln.split();doc=docs[g];doc['alternate']=alt[g]
        assert len(cols)==len(doc['plan']),(g,cols)
        turns=[]; intros={}
        for j,(key,code) in enumerate(zip(doc['plan'],cols)):
            # candidate, role/polarity or ?, context flag @. Actual adjudicated meaning takes priority.
            if code=='skip':
                assert not key.startswith('intro') and all('describe the earlier sound briefly' in draft(doc,key,i) for i in (0,1))
                continue
            cand=int(code[0]);tag=code[1:].rstrip('@');ctx=int(code.endswith('@'))
            # A bare ellipsis in both local candidates is an empty author turn.
            # Borrow the independently authored pronoun from the same discourse position.
            if cand==4:
                assert key=='recent1' and all(draft(doc,key,i).strip('.?… ')=='' for i in (0,1))
                q=draft(docs['1'],key,1)
            else:q=draft(doc,key,cand)
            assert '?' in q and len(q)<460,(g,key,q)
            if tag=='?':role=None;inv=None
            else:
                role='ABCD'.index(tag[0]);inv=None if tag[1]=='?' else int(tag[1]=='-')
                assert tag[1] in '+-?' and len(tag)==2 and role<len(doc['terms'])
            if key.startswith('intro'):
                assert role==int(key[5:]) and inv in (0,None) and ctx==0
                intros[role]=len(turns)
            turns.append(dict(question=q,role=role,invert=inv,context=ctx,kind=key,candidate=cand))
        lang[g]=dict(writer=turns[0]['question'],turns=turns[1:],intro_turns=[intros[j] for j in range(len(intros))])
    assert len(lang)==len(docs)==len(clips)//8
    for c in clips:c.update(lang[str(c['group'])])
    for g in range(len(lang)):
        batch=[c for c in clips if c['group']==g];n=len(batch[0]['labels'])
        assert len(batch)==8 and len({c['writer'] for c in batch})==1
        for a,b in itertools.combinations(range(n),2):
            assert {(c['bits'][a],c['bits'][b]) for c in batch}==set(itertools.product((0,1),repeat=2))
        assert all(sum(c['bits'][j] for c in batch)==4 for j in range(n))
    prior=[]
    for f in ('confirm','read_length','split_store','opus_confirm','route_replication','adaptive_route','natural_dialog','referent_route','three_event'):
        r=read(R/f/'manifest.json');prior+=r if isinstance(r,list) else r['dev']+r['test']
    for k in ('id','uploader','sha256'):
        vals={r[k] for r in clips};assert len(vals)==len(clips) and vals.isdisjoint(r[k] for r in prior)
    assert all(sha(Path(r['path']))==r['sha256'] for r in clips)
    return clips
def main():
    clips=build();seal(D/'manifest.json',clips)
    sys.path.insert(0,str((R/'opus_confirm').resolve()))
    from encode import encode
    if not (D/'streams.json').exists():
        def stream(c):
            cache=R/'cache/topic_tracker/preencode'/(c['id']+'.json')
            if cache.exists():
                z=read(cache)
                b=R/'cache/opus_confirm/streams'/(c['id']+'-split.ogg')
                if z['writer']==c['writer'] and sha(b)==z['info']['split']['sha256']:
                    assert len(c['writer'].encode())+b.stat().st_size+3<=24576
                    return c['id'],z['info']
            return encode(c)
        with ThreadPoolExecutor(3) as ex:seal(D/'streams.json',dict(ex.map(stream,clips)))
    for ln in (D/'pretest.sha256').read_text().splitlines():
        h,p=ln.split();assert sha(Path(p))==h
    paths=[D/f for f in ('tracker.py','sources.py','extend.py','cube_pool.json','pool.json','author.py','author_alt.py','alternates.json','briefs.json','author_raw.json','language.py','review.tsv','preencode.py','protocol.txt','pretest.sha256','manifest.json','streams.json','freeze.py','score.py')]+[R/'referent_route/resolver.py',R/'adaptive_route/routing.py',R/'adaptive_route/weights.json',R/'cache/confirm/vocabulary.csv',R/'natural_dialog/score.py',R/'natural_dialog/common.py',R/'opus_dialog/evaluate.py',R/'model_panel/gemma3n/files.json']
    hashes={str(p):sha(p) for p in paths}
    old=read(R/'three_event/frozen.json');assert all(old[k]==hashes[k] for k in old.keys()&hashes.keys())
    seal(D/'frozen.json',hashes)
    print(len(clips),'recordings,',sum(len(c['turns']) for c in clips),'followups sealed.',flush=True)
if __name__=='__main__':main()

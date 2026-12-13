from concurrent.futures import ThreadPoolExecutor
import json,hashlib,re,sys
from pathlib import Path
from source import D,C,NOUN,seal
sys.path.insert(0,str((D.parent/'topic_tracker').resolve()))
from language import numbered
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    drafts=json.loads((D/'drafts.json').read_text())
    alternatives=json.loads((D/'alternate_lines.json').read_text())
    choices=json.loads((D/'review.json').read_text())
    clips=json.loads((D/'clips.json').read_text())
    scripts={}
    for k, picks in choices.items():
        script=[]
        for j,pick in enumerate(picks,1):
            if isinstance(pick,int):line=numbered(drafts[k]['candidates'][pick])[j]
            elif pick.startswith('style/'):
                _,style,selection=pick.split('/')
                line=numbered(drafts[style]['candidates'][int(selection)])[j]
            else:
                act,candidate,number=pick.split('/')
                line=numbered(alternatives[act]['candidates'][int(candidate)])[int(number)]
            if j==8:
                # The author wrote "third sound"; specify discourse order to rule out recording time.
                assert 'the third sound' in line
                line=line.replace('the third sound','the third sound I asked about')
            script.append(line)
        assert len(script)==8
        scripts[k]=script
        assert all(q.endswith('?') for q in scripts[k])
    # Rotate scripts across recordings independently of audio content and outcomes.
    for c in clips:
        k=str(c['group']%len(scripts));c['script']=int(k)
        qs=scripts[k].copy()
        for j,q in enumerate(qs):
            for letter,cls in zip('ABC',c['classes']):q=q.replace('SOUND_'+letter,NOUN[cls])
            assert not re.search(r'SOUND[_ ]',q)
            qs[j]=q
        c['writer']=qs[0]
        specs=[('intro_B',1,0,0),('recent_B',1,0,1),('intro_C',2,0,0),('return_B',1,0,1),
               ('return_A',0,0,1),('absent_B',1,1,1),('return_C',2,0,1)]
        c['turns']=[dict(question=q,kind=kind,role=role,invert=neg,context=ctx) for q,(kind,role,neg,ctx) in zip(qs[1:],specs,strict=True)]
        donor=[v for v in clips if v['parent']==c['parent'] and v['bits']==[c['bits'][0],1-c['bits'][1],c['bits'][2]]]
        assert len(donor)==1 and abs(donor[0]['start']-c['start'])>=6
        c['donor']=donor[0]['id']
    assert len({c['sha256'] for c in clips})==len(clips) and all(sha(Path(c['path']))==c['sha256'] for c in clips)
    seal(D/'manifest.json',clips)
    sys.path.insert(0,str((D.parent/'opus_confirm').resolve()))
    from encode import encode
    if not (D/'streams.json').exists():
        with ThreadPoolExecutor(3) as pool:seal(D/'streams.json',dict(pool.map(encode,clips)))
    prior=json.loads((D.parent/'topic_tracker/frozen.json').read_text())
    assert all(sha(Path(p))==h for p,h in prior.items())
    paths=[D/p for p in ('annotation_audit.json','verify_annotations.py','sources.json','clips.json','manifest.json','streams.json','source.py','author.py','drafts.json','clarifications.py','alternate_lines.json','review.json','protocol.txt','freeze.py','score_context.py')]
    paths.extend([D.parent/'topic_tracker/frozen.json',D.parent/'resolved_reader/run_reader.py',D.parent/'opus_confirm/experiment.py'])
    seal(D/'frozen.json',{str(p):sha(p) for p in paths})
if __name__=='__main__':main()

"""Secondary fixed-history diagnostic: replay each archived coordinate on direct-listen histories."""
import json,struct,sys
from pathlib import Path
import pandas as pd
from resolver import resolve

D=Path('final_event_k4/referent_route')
sys.path.insert(0,str((D.parent/'adaptive_route').resolve()))
from routing import Router

def main():
    clips={c['id']:c for c in json.loads((D/'manifest.json').read_text())}
    fits=json.loads((D.parent/'adaptive_route/weights.json').read_text())
    out=[]
    for model in ('qwen','dasheng','voxtral'):
        router=Router(fits,model)
        hd=json.loads((D/model/'headers.json').read_text())
        records=pd.read_csv(D/model/'scores.csv',dtype={'id':str})
        for (cid,seed),z in records[records.arm=='listen'].groupby(['id','seed']):
            c=clips[cid]; source=c['writer']
            m=struct.unpack('<f',b'\0\0'+bytes.fromhex(hd[cid][str(seed)]))[0]
            hist=[(source,int(m>0))]
            for t in z.sort_values('turn').itertuples():
                q=t.question
                inp,label,neg,fired=resolve(hist,q)
                if t.context:
                    noun=t.target.replace('_',' ').split('(')[0].strip().lower()
                    exact=(source if t.role=='old' and not t.invert else
                           f"Is the sound of {noun} {'absent from' if t.invert else 'audible in'} the recording?")
                    for method,prompt in [('original',q),('rewrite',inp),('annotated',exact)]:
                        b=router.decide(source,prompt,m,seed)[0]
                        a=t.answer if b=='audio' else int((m>0)^(b=='opposite'))
                        out.append(dict(model=model,id=cid,group=c['group'],seed=seed,turn=t.turn,role=t.role,method=method,acc=int(a==t.truth),audio=int(b=='audio')))
                hist.append((q,t.answer))
    frame=pd.DataFrame(out)
    frame.groupby(['model','method'])[['acc','audio']].mean().mul(100).to_csv(D/'matched_diagnostic.csv',float_format='%.3f')
if __name__=='__main__': main()

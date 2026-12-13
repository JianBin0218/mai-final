"""Replay actual Qwen seed-17 answers for the 132 second-topic cases motivating this study."""
import csv,json,re,struct
from pathlib import Path
from tracker import Tracker
import resolver as old
D=Path('final_event_k4/topic_tracker')
if __name__=='__main__':
    p=D.parent/'three_event'
    cs={c['id']:c for c in json.loads((p/'manifest.json').read_text())}
    hs=json.loads((p/'qwen/headers.json').read_text())
    histories={};states={};out=[]
    for row in csv.DictReader((p/'qwen/scores.csv').open()):
        if row['arm']!='axis' or row['seed']!='17':continue
        cid=row['id'];c=cs[cid];q=row['query']
        if cid not in histories:
            v=struct.unpack('<f',b'\0\0'+bytes.fromhex(hs[cid]['17']['axis']))[0]>0
            histories[cid]=[(c['writer'],v)];states[cid]=Tracker();states[cid].observe(c['writer'],v)
        hist=histories[cid];st=states[cid]
        if row['context']=='1' and row['role']=='1':
            patch=lambda s:re.sub(r'\bmiddle\b','second',s,flags=re.I)
            _,pl,pi,pf=old.resolve([(patch(u),a) for u,a in hist],patch(q))
            _,_,ev,neg,fired,_=st.resolve(q);gold=row['goal'];gi=bool(int(row['invert']))
            out.append(dict(id=cid,group=c['group'],query=q,original=row['label']==gold,patch=pl==gold,tracker=ev==gold,
                       tracker_full=bool(ev==gold and neg==gi and fired),patch_full=bool(pl==gold and pi==gi and pf)))
        ans=bool(int(row['answer']));hist.append((q,ans));st.observe(q,ans)
    assert len(out)==132
    summary={k:sum(r[k] for r in out) for k in ('original','patch','tracker','tracker_full','patch_full')}
    (D/'development.json').write_text(json.dumps(dict(n=len(out),counts=summary),indent=2)+'\n');print(summary)

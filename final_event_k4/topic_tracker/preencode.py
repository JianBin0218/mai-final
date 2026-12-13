"""Read the completed intro drafts on file-replacement events and encode without test predictions."""
from concurrent.futures import ThreadPoolExecutor
import ctypes,json,os,sys
from pathlib import Path
from language import D,draft
R=D.parent
sys.path.insert(0,str((R/'opus_confirm').resolve()))
from encode import encode
def main():
    cs=json.loads((D/'pool.json').read_text());cache=R/'cache/topic_tracker/preencode';cache.mkdir(parents=True,exist_ok=True)
    lib=ctypes.CDLL(None);fd=lib.inotify_init1(0);lib.inotify_add_watch(fd,os.fsencode(D),0x180)
    processed=set();p=D/'author_raw.json'
    def job(c):
        cid=c['id'];j=cache/(cid+'.json')
        if j.exists() and json.loads(j.read_text())['writer']==c['writer']:return
        _,info=encode(c)
        t=j.with_suffix('.part');t.write_text(json.dumps(dict(writer=c['writer'],info=info)));t.replace(j)
    with ThreadPoolExecutor(3) as pool:
        while len(processed)<len(cs)//8:
            docs=json.loads(p.read_text()) if p.exists() else {}
            for k,doc in docs.items():
                if k in processed:continue
                writer=draft(doc,'intro0')
                if '?' in writer:list(pool.map(job,[dict(c,writer=writer) for c in cs if c['group']==int(k)]))
                processed.add(k)
            if len(processed)<len(cs)//8:os.read(fd,65536)
if __name__=='__main__':main()

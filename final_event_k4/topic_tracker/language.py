"""Display blind drafts without loading recording IDs, event truth or predictions."""
import re,json,sys
from pathlib import Path
D=Path('final_event_k4/topic_tracker')
def clean(s):
    return re.sub(r'\[([^\]]+)\]', r'\1', s.replace('*','')).strip().strip('"“” ')
def numbered(body):
    out={}
    for ln in body.strip().splitlines():
        m=re.match(r'\s*[*-]*\s*(?:Turn\s+)?(\d+)\s*[.):–-]\s*[*]*\s*(.*)',ln,re.I)
        if m:out[int(m[1])]=clean(m[2])
    return out
def draft(doc,key,scroll=0):
    if scroll>=2:
        extra=doc['alternate']
        if key not in extra['kinds']:return ''
        return numbered(extra['text'][scroll-2]).get(extra['kinds'].index(key)+1,'')
    if key.startswith('intro'):return numbered(doc['intro']['text'][scroll]).get(int(key[5:])+1,'')
    if key=='anchor1':
        return clean(re.sub(r'^\s*(?:1[.)]\s*)?','',doc['anchor']['text'][scroll].strip()))
    return numbered(doc['ref']['text'][scroll]).get(doc['plan'].index(key)+1,'')
if __name__=='__main__':
    raw=json.loads((D/'author_raw.json').read_text())
    for k in range(int(sys.argv[1]),int(sys.argv[2])):
        if str(k) not in raw:continue
        doc=raw[str(k)];print('GROUP',k,doc['terms'])
        for key in doc['plan']:print(key,draft(doc,key), '|',draft(doc,key,1))

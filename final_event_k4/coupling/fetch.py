"""Download only selected public source files. No substitutions on failure."""
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen,Request
import hashlib
import os
from sources import D,C,digest,read

def verify(row,data):
    if 'blob' in row:
        actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        assert actual==row['blob'],row['name']
    else:
        assert digest(data)==row['sha256'],row['name']

def fetch(row):
    target=C/'audio'/row['name']
    if target.is_file():
        verify(row,target.read_bytes())
        return
    request=Request(row['url'],headers={'User-Agent':'audio-memory-research/1.0'})
    for attempt in range(3):
        try:
            with urlopen(request,timeout=75) as response:
                data=response.read()
            verify(row,data)
            part=target.with_suffix('.part')
            part.write_bytes(data)
            part.replace(target)
            return
        except OSError as error:
            if attempt==2:
                print(row['name'],str(error)[:100],flush=True)
                return row['name']

def main():
    assert len(os.sched_getaffinity(0))<=4
    (C/'audio').mkdir(parents=True,exist_ok=True)
    items=[r for v in read(D/'sources.json').values() for g in v for r in g]
    assert len({r['name'] for r in items})==len(items)==320
    with ThreadPoolExecutor(max_workers=3) as pool:
        failed=list(filter(None,pool.map(fetch,items)))
    if failed:
        raise RuntimeError(f'{len(failed)} incomplete downloads')
    print('Verified',len(items),'public source files')

if __name__=='__main__':
    main()

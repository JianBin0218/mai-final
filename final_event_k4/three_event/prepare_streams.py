"""Encode from the chosen opening and PCM only. Follow-up texts are not encoder inputs."""
import sys
from concurrent.futures import ThreadPoolExecutor
from freeze import D,R,read,immutable,numbered

def main():
    rows=read(D/'pool.json')
    authors={'L':read(D/'author_raw.json'),'G':read(D/'author_gemma.json')}
    lines=[v.split() for v in (D/'review_descriptive.tsv').read_text().splitlines()]
    sources={int(g):numbered(authors[intro[0]][g]['candidates'][int(intro[1:])])[0] for g,intro,*_ in lines}
    for c in rows: c['writer']=sources[c['group']]
    sys.path.insert(0,str((R/'opus_confirm').resolve()))
    from encode import encode
    with ThreadPoolExecutor(3) as ex: immutable(D/'streams.json', dict(ex.map(encode,rows)))
if __name__=='__main__':main()

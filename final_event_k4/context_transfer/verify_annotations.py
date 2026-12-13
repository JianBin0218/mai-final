"""Cross-check all selected frame labels against a second versioned copy of the source metadata."""
import csv,hashlib,io,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from source import C,D,seal

REPO='ltuncay/chime-starss23'
REV='7a4e155c56e6e4497d5aa58ef339b2f9011dce56'

def main():
    r=requests.get(f'https://huggingface.co/api/datasets/{REPO}/revision/{REV}',timeout=30)
    r.raise_for_status()
    paths={Path(x['rfilename']).stem:x['rfilename'] for x in r.json()['siblings']
           if 'metadata_dev.zip.contents' in x['rfilename'] and x['rfilename'].endswith('.csv')}
    def verify(p):
        parent=p['parent'];path=paths[parent]
        res=requests.get(f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{path}',timeout=30);res.raise_for_status()
        alternate=list(csv.reader(io.StringIO(res.text)))
        with (C/'labels'/(parent+'.csv')).open() as f:assert list(csv.reader(f))==alternate,parent
        return parent,dict(path=path,frames_and_sources=len(alternate),sha256=hashlib.sha256(res.content).hexdigest())
    with ThreadPoolExecutor(3) as pool:
        checked=dict(pool.map(verify,json.loads((D/'sources.json').read_text())['parents']))
    seal(D/'annotation_audit.json',dict(repository=REPO,revision=REV,parents=checked))
    print('Exact annotation rows match for',len(checked),'parents')
if __name__=='__main__':main()

"""Acquire the official public DESED evaluation archive and check the upstream MD5."""
from urllib.request import urlopen
from pathlib import Path
from hashlib import md5
import tarfile
import shutil
from sources import C,D,read,sha,digest

URL='https://zenodo.org/records/4560759/files/DESED_public_eval.tar.gz?download=1'
ARCH=C/'domestic'/'DESED_public_eval.tar.gz'
LABEL_SHA='da3f978674311b6a7a86224a58ebab9e45d66c1d0b32ad3bd6c126cb4af76f5d'
MD5='c1bf328257523f7e93244f3c1b160eb4'

def checksum(p):
    obj=md5()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            obj.update(block)
    return obj.hexdigest()

def acquire():
    if not ARCH.exists():
        ARCH.parent.mkdir(exist_ok=True,parents=True)
        part=ARCH.with_suffix('.part')
        with urlopen(URL,timeout=240) as u,part.open('wb') as f:
            shutil.copyfileobj(u,f,length=1<<20)
        assert checksum(part)==MD5
        part.replace(ARCH)
    assert checksum(ARCH)==MD5

def audio_paths(chosen):
    acquire()
    assert len(chosen)==len(set(chosen)) and all(Path(k).name==k and k.endswith('.wav') for k in chosen)
    wanted=set(chosen)
    label=False
    with tarfile.open(ARCH,mode='r|gz') as tar:
        for m in tar:
            if not m.isfile(): continue
            name=Path(m.name).name
            if name=='public.tsv':
                label=digest(tar.extractfile(m).read())==LABEL_SHA
                continue
            if name not in wanted:
                continue
            data=tar.extractfile(m).read()
            dest=ARCH.parent/name
            if dest.exists():
                assert sha(dest)==digest(data)
            else:
                tmp=dest.with_suffix('.part')
                tmp.write_bytes(data)
                tmp.replace(dest)
            wanted.remove(name)
    assert label and not wanted,(label,len(wanted))

if __name__=='__main__':
    acquire()
    print('Verified official DESED public evaluation audio',ARCH.stat().st_size)

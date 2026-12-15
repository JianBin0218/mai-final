"""Pin the human-question check. Use every yes/no item on the official Clotho-AQA test list."""
import csv,os,io,json,sys,zipfile,hashlib,unicodedata,collections
import urllib.request
from pathlib import Path
import soundfile as sf
from worker import K,A,C
from sources import sha,read,freeze,digest
from render import fingerprint

PHASE=Path('phase2/a-final-v1')
ROOT=C/'crowd'
URLs='https://zenodo.org/records/6473207/files/'
DEFAULT=Path('/tmp2/b12902071/m_final/data/clotho/audio.zip')
MD5={'audio_files.zip':'48c2c46ccd71dc06121228e2ed68d6b9',
     'clotho_aqa_metadata.csv':'e555d8a5a4b275ca7c437a33c0739d65',
     'clotho_aqa_test.csv':'6fd0e75dffba561805fa37c668ce99a4'}


def pinned(name):
    dest=ROOT/name
    if name=='audio_files.zip':
        local=Path(os.environ.get('CLOTHO_AQA_ZIP',str(DEFAULT)))
        if local.is_file():dest=local
    if not dest.is_file():
        tmp=dest.with_suffix('.part')
        with urllib.request.urlopen(URLs+name+'?download=1',timeout=180) as src,tmp.open('wb') as f:
            while chunk:=src.read(1048576):f.write(chunk)
        src=tmp
    else:src=dest
    h=hashlib.md5()
    with src.open('rb') as f:
        while chunk:=f.read(1048576):h.update(chunk)
    assert h.hexdigest()==MD5[name]
    if src!=dest:src.replace(dest)
    return dest


def main():
    (ROOT/'audio').mkdir(parents=True,exist_ok=True)
    prior={r['recording'] for r in read(PHASE/'manifest.json')['rows']}
    assert len(prior)==257
    votes=collections.defaultdict(list)
    with pinned('clotho_aqa_test.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            key=(row['file_name'],row['QuestionText'].strip())
            votes[key].append(row['answer'].strip().lower())
    by=collections.defaultdict(list)
    for (f,q),a in votes.items():
        assert len(a)==3
        if set(a)<={'yes','no'}:
            by[f].append((q,a.count('yes')))
    assert len(votes)==2838 and len(by)==473 and all(len(v)==4 for v in by.values())
    with pinned('clotho_aqa_metadata.csv').open(encoding='utf-8-sig',newline='') as f:
        infos={r['file_name']:r for r in csv.DictReader(f)}
    data=[]
    with zipfile.ZipFile(pinned('audio_files.zip')) as z:
        members={}
        for name in z.namelist():
            if name.endswith('.wav') and '__MACOSX' not in name:
                assert Path(name).name not in members
                members[Path(name).name]=name
        for index,name in enumerate(sorted(by)):
            info=infos[name]
            author=unicodedata.normalize('NFC',info['manufacturer']).strip().casefold()
            assert author
            payload=z.read(members[name])
            path=ROOT/'audio'/f'c{index:03d}.wav'
            wave=digest(payload)
            if path.exists():assert sha(path)==wave
            else:
                temp=path.with_suffix('.part')
                temp.write_bytes(payload)
                temp.replace(path)
            props=sf.info(path)
            assert 0<props.duration<31
            prompts,n_yes=zip(*by[name])
            bits=[int(v>=2) for v in n_yes]
            data.append(dict(key=f'c{index:03d}',file=name,path=str(path),stems=list(prompts),
                yes=list(n_yes),bits=bits,unanimous=all(t in (0,3) for t in n_yes),
                balanced=sum(bits)==2,earlier=name in prior,author=digest(author.encode()),
                source=info['sound_link'],license=info['license'],wave=wave,pcm=fingerprint(path),
                frames=props.frames,rate=props.samplerate,duration=props.duration))
    assert len({r['pcm'] for r in data})==len(data)
    assert sum(r['earlier'] for r in data)==len(prior)
    sets=collections.defaultdict(list)
    for r in data:
        if r['balanced']:sets[r['author']].append(r)
    def key(r):return digest(('reuse-20261214|'+r['file']).encode())
    unique=[min(v,key=key) for v in sets.values()]
    unique.sort(key=lambda r:(r['duration'],key(r)))
    assert len(unique)==198
    swaps={}
    for a,b in zip(unique[::2],unique[1::2]):
        assert a['author']!=b['author'] and a['pcm']!=b['pcm']
        swaps[a['key']]=b['key']
        swaps[b['key']]=a['key']
    report={}
    for k,rows in [('all',data),('balanced',[r for r in data if r['balanced']]),('unique',unique)]:
        report[k]=dict(n=len(rows),binary_questions=4*len(rows),
            authors=len({r['author'] for r in rows}),yes=sum(sum(r['bits']) for r in rows),
            prior=sum(r['earlier'] for r in rows),unanimous=sum(r['unanimous'] for r in rows),
            unknown_id=sum(not r['source'] for r in rows),
            range_seconds=[min(r['duration'] for r in rows),max(r['duration'] for r in rows)])
    assert report['balanced']['n']==248
    print(report,flush=True)
    freeze(A/'crowd.json',dict(official_md5=MD5,official_url=URLs,old_manifest=sha(PHASE/'manifest.json'),
        license=sha(PHASE/'LICENSE-Clotho-AQA.txt'),recordings=data,swaps=swaps,summary=report))
if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()

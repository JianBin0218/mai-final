"""A disjoint balanced sample from the official Clotho-AQA train annotations."""
import collections
import csv
import hashlib
import html
import os
from pathlib import Path
import re
import sys
import unicodedata
import urllib.request
import zipfile

from worker import A,C,D
from sources import digest,freeze,read,sha
from nat_audio import put,SIZES

DEFAULT=Path('/tmp2/b12902071/m_final/data/clotho/audio.zip')
MD5={'audio_files.zip':'48c2c46ccd71dc06121228e2ed68d6b9',
     'clotho_aqa_metadata.csv':'e555d8a5a4b275ca7c437a33c0739d65'}
URLs='https://zenodo.org/records/6473207/files/'

ROOT=C/'field'
OLD=DEFAULT.parent
HISTORY=A/'field_history.json'
DATA=A/'field.json'
WAVES=A/'field_opus.json'
EXPECTED=dict(MD5,clotho_aqa_train='508513b91001ab17e641eaaa162ca045',clotho_aqa_val='41b8f6d906a57d7a5a4ee02bbcdefcc9')


def key(name):
    v=unicodedata.normalize('NFC',html.unescape(name)).casefold()
    # Handle punctuation substitutions in historical file names.
    return digest(re.sub(r'[\W_]+','',v).encode())


def author(name):
    u=unicodedata.normalize('NFC',name).strip().casefold()
    assert u
    return digest(u.encode())


def identity(name):
    return digest(('field-20261215|'+name).encode())


def source_csv(split):
    name='clotho_aqa_'+split+'.csv'
    path=ROOT/name
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        local=OLD/name
        if split=='metadata':local=C/'crowd'/name
        if local.exists():raw=local.read_bytes()
        else:
            with urllib.request.urlopen(URLs+name+'?download=1',timeout=180) as stream:raw=stream.read()
        assert hashlib.md5(raw).hexdigest()==EXPECTED.get(name,EXPECTED.get(name[:-4]))
        path.write_bytes(raw)
    assert hashlib.md5(path.read_bytes()).hexdigest()==EXPECTED.get(name,EXPECTED.get(name[:-4]))
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def source_id(meta):
    v=re.search(r'/sounds/([0-9]+)',meta['sound_link'])
    if v:return v.group(1)


def previous(infos):
    snapshot=read(HISTORY)
    assert snapshot['program']==sha(A/'field_history.py')
    assert snapshot['inventory']==sha(A/'exclusions.json') and snapshot['reserve']==sha(A/'reserve_waves.json')
    names={n for v in snapshot['old'].values() for n in v}
    ex=read(D/'exclusions.json')
    ids=set().union(*(ex[k] for k in ('prior_fsd','prior_esc','all_esc','urban')))
    people=set(read(A/'exclusions.json')['uploader_hashes'])|set(ex['blocked_user_hashes'])
    for archive in (read(D/'sources.json'),read(A/'sources.json'),read(A/'reserve.json')['parts']):
        for groups in archive.values():
            for g in groups:
                for r in g:
                    ids.add(r['id'])
                    if 'uploader_hash' in r:people.add(r['uploader_hash'])
    for r in infos:
        if key(r['file_name']) in names:
            ids.add(source_id(r))
            if r['manufacturer'].strip():people.add(author(r['manufacturer']))
    people.update(r['author'] for r in read(A/'crowd.json')['recordings'])
    ids.discard(None)
    return names,ids,people,set(snapshot['pcm'])


def selection():
    infos=source_csv('metadata')
    by_name={r['file_name']:r for r in infos}
    normalized=collections.defaultdict(list)
    for r in infos:normalized[key(r['file_name'])].append(r)
    names,ids,people,pcm=previous(infos)
    votes=collections.defaultdict(list)
    rows=source_csv('train')
    for r in rows:
        votes[r['file_name'],r['QuestionText'].strip()].append(r['answer'].strip().casefold())
    binary=collections.defaultdict(list)
    for (name,stem),v in votes.items():
        if len(v)==3 and set(v)<={'yes','no'}:
            binary[name].append((stem,v.count('yes')))
    counts=collections.Counter(train=len({r['file_name'] for r in rows}))
    chosen={}
    for name,items in sorted(binary.items(),key=lambda pair:identity(pair[0])):
        if len(items)!=4:continue
        counts['four']+=1
        stems,yes=zip(*items)
        bits=[int(x>=2) for x in yes]
        if sum(bits)!=2:continue
        counts['balanced']+=1
        if name in by_name:r=by_name[name]
        else:
            r,=normalized[key(name)]
        if key(name) in names:
            counts['earlier_file']+=1
            continue
        if not (r['manufacturer'].strip() and source_id(r)):
            counts['incomplete']+=1
            continue
        a=author(r['manufacturer'])
        if source_id(r) in ids:
            counts['earlier_id']+=1
            continue
        if a in people:
            counts['earlier_author']+=1
            continue
        if a in chosen:
            counts['same_author']+=1
            continue
        chosen[a]=dict(file=name,member=r['file_name'],id=source_id(r),author=a,
            source=r['sound_link'],license=r['license'],stems=list(stems),yes=list(yes),
            bits=bits,unanimous=all(i in (0,3) for i in yes))
    data=list(chosen.values())
    counts['odd']=len(data)%2
    if counts['odd']:data.pop()
    counts['used']=len(data)
    assert len(data)==len({r['id'] for r in data}) and len(data)>0
    assert sum(v for k,v in counts.items() if k not in ('four','balanced','train'))==counts['balanced']
    for i,r in enumerate(data):r['key']=f'f{i:03d}'
    return data,dict(counts),pcm


def materialize():
    from crowd_data import pinned
    from render import fingerprint
    import soundfile as sf
    data,counts,seen=selection()
    print('Balanced and exclusions',counts,flush=True)
    with zipfile.ZipFile(pinned('audio_files.zip')) as z:
        members={}
        for name in z.namelist():
            if name.endswith('.wav') and '__MACOSX' not in name:
                assert Path(name).name not in members
                members[Path(name).name]=name
        for r in data:
            name=r['file'] if r['file'] in members else r['member']
            if name not in members:
                name,=[n for n in members if key(n)==key(r['file'])]
            assert key(name)==key(r['file'])
            r['zip_name']=name
            payload=z.read(members[name])
            p=ROOT/'audio'/(r['key']+'.wav')
            put(p,payload)
            props=sf.info(p)
            assert 0<props.duration<31
            code=fingerprint(p)
            assert code not in seen
            seen.add(code)
            r.update(path=str(p),wave=digest(payload),pcm=code,frames=props.frames,
                     rate=props.samplerate,duration=props.duration)
    ordered=sorted(data,key=lambda r:(r['duration'],identity(r['file'])))
    swap={}
    for a,b in zip(ordered[::2],ordered[1::2]):
        swap[a['key']]=b['key']
        swap[b['key']]=a['key']
    freeze(DATA,dict(history=sha(HISTORY),md5=EXPECTED,base=URLs,counts=counts,recordings=data,swaps=swap,
         unanimous=sum(v['unanimous'] for v in data),
         seconds=[ordered[0]['duration'],ordered[-1]['duration']]))
    print('Unique disjoint, both swap directions',len(data),sha(DATA),flush=True)


def rows():
    o=read(DATA)
    assert o['history']==sha(HISTORY) and o['md5']==EXPECTED
    records=o['recordings']
    v={r['key']:r for r in records}
    swap=o['swaps']
    n=len(records)
    assert n==len(v)==o['counts']['used'] and set(v)==set(swap) and n%2==0
    for k in ('author','id','file','pcm','wave'):assert len({r[k] for r in records})==n
    assert not set(read(HISTORY)['pcm'])&{r['pcm'] for r in records}
    assert list(v)==[r['key'] for r in sorted(records,key=lambda x:identity(x['file']))]
    ordered=sorted(records,key=lambda r:(r['duration'],identity(r['file'])))
    for i,r in enumerate(ordered):
        assert swap[r['key']]==ordered[i^1]['key']
        assert sum(r['bits'])==2 and len(set(r['stems']))==len(r['bits'])==4
        assert r['bits']==[int(x>=2) for x in r['yes']]
    return v,swap


def path(m,k,kind):
    return ROOT/m/kind/(k+'.bin')


def generate():
    import packet_opus as codec
    clips,_=rows()
    out={}
    for k,r in clips.items():
        p=Path(r['path'])
        assert sha(p)==r['wave']
        x=codec.mono(p)
        codes={}
        for m,n in SIZES.items():
            raw=codec.pack(x,n)
            assert len(raw)==n
            put(path(m,k,'opus'),raw)
            y=codec.unpack(raw)
            assert len(y)==len(x) and 0<len(y)<=30*codec.RATE
            codes[m]=dict(file=digest(raw),pcm=digest(y.tobytes()),samples=len(y),size=n)
        out[k]=dict(wave=r['wave'],codes=codes)
    freeze(WAVES,dict(files=out,version=codec.VERSION,program=sha(A/'packet_opus.py')))


def verify(cache=False):
    clips,_=rows()
    obj=read(WAVES)
    assert obj['version']=='libopus 1.6.1' and obj['program']==sha(A/'packet_opus.py')
    assert set(obj['files'])==set(clips)
    for k,r in clips.items():
        z=obj['files'][k]
        assert z['wave']==r['wave']
        if cache:assert sha(Path(r['path']))==r['wave']
        for m,n in SIZES.items():
            info=z['codes'][m]
            assert info['size']==n and abs(info['samples']-16000*r['duration'])<=1.01
            if cache:
                f=path(m,k,'opus')
                assert f.stat().st_size==n and sha(f)==info['file']
    return sha(WAVES)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--make' in sys.argv:
        materialize()
        generate()
    print('Fixed recordings and Opus checks',read(DATA)['counts'],verify('--cache' in sys.argv or '--make' in sys.argv))

"""Prepare the short-answer extension on previously unscored training-list prompts."""
import collections
import os
from pathlib import Path
import sys
import zipfile
import field_data as field
import nat_audio as earlier
from worker import A,C
from nat_audio import SIZES,put
from design import read,sha
from sources import digest,freeze

DATA=A/'reply_inputs.json'
ANSWERS=A/'reply_annotations.json'
WAVES=A/'reply_streams.json'
ROOT=C/'reply'


def annotated():
    rows=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in field.source_csv('train'):
        rows[r['file_name']][r['QuestionText'].strip()].append(r['answer'].strip())
    return rows


def split(questions):
    y=[q for q,a in questions.items() if len(a)==3 and {t.casefold() for t in a}<={'yes','no'}]
    w=[q for q in questions if q not in y]
    return y,w


def remaining(train):
    """Apply the same inventory and deterministic order, omitting the binary balance filter."""
    base,_=field.rows()
    claimed={r['author'] for r in base.values()}
    infos=field.source_csv('metadata')
    names,ids,people,seen=field.previous(infos)
    by_name={r['file_name']:r for r in infos}
    normalized=collections.defaultdict(list)
    for r in infos:normalized[field.key(r['file_name'])].append(r)
    chosen={}
    counts=collections.Counter()
    for name in sorted(train,key=field.identity):
        if field.key(name) in names:
            counts['earlier_file']+=1
            continue
        if name in by_name:r=by_name[name]
        else:r,=normalized[field.key(name)]
        identifier=field.source_id(r)
        if not r['manufacturer'].strip() or not identifier:
            counts['incomplete']+=1
            continue
        if identifier in ids:
            counts['earlier_id']+=1
            continue
        binary,words=split(train[name])
        if len(binary)!=4 or len(words)!=2 or any(len(v)!=3 for v in train[name].values()):
            counts['format']+=1
            continue
        user=field.author(r['manufacturer'])
        if user in people:
            counts['earlier_author']+=1
            continue
        if user in claimed:
            counts['reserved_author']+=1
            continue
        if user in chosen:
            counts['same_author']+=1
            continue
        chosen[user]=dict(file=name,member=r['file_name'],id=identifier,author=user,
                source=r['sound_link'],license=r['license'],stems=binary,key=f'w{len(chosen):03d}')
    counts['used']=len(chosen)
    assert len(chosen)==84 and sum(counts.values())==len(train)==1174
    return list(chosen.values()),dict(counts),seen|{r['pcm'] for r in base.values()}


def fresh_waves(items,seen):
    from crowd_data import pinned
    from render import fingerprint
    import soundfile as sf
    with zipfile.ZipFile(pinned('audio_files.zip')) as store:
        members={}
        for name in store.namelist():
            if name.endswith('.wav') and '__MACOSX' not in name:
                assert Path(name).name not in members
                members[Path(name).name]=name
        for r in items:
            name=r['file'] if r['file'] in members else r['member']
            if name not in members:name,=[n for n in members if field.key(n)==field.key(r['file'])]
            assert field.key(name)==field.key(r['file'])
            path=ROOT/'audio'/(r['key']+'.wav')
            put(path,store.read(members[name]))
            props=sf.info(path)
            assert 0<props.duration<31
            pcm=fingerprint(path)
            assert pcm not in seen,r['key']
            seen.add(pcm)
            r.update(zip_name=name,path=str(path),wave=sha(path),pcm=pcm,frames=props.frames,
                     rate=props.samplerate,duration=props.duration)


def paired(items):
    order=sorted(items,key=lambda r:(r['duration'],field.identity(r['file'])))
    return {r['key']:order[i^1]['key'] for i,r in enumerate(order)}


def materialize():
    train=annotated()
    chosen,counts,seen=remaining(train)
    fresh_waves(chosen,seen)
    extra={r['key']:r for r in chosen}
    primary,partners=field.rows()
    data,refs={},{}
    for k,r in {**extra,**primary}.items():
        initial,q=split(train[r['file']])
        assert initial==r['stems'] and len(q)==2
        data[k]=q
        refs[k]=[train[r['file']][t] for t in q]
    assert len(refs)==164
    meta=field.ROOT/'clotho_aqa_train.csv'
    freeze(DATA,dict(earlier=sha(field.HISTORY),field=sha(field.DATA),train=sha(meta),counts=counts,
                     recordings=chosen,prompts=data,swap=paired(chosen)))
    freeze(ANSWERS,dict(train=sha(meta),labels=refs))
    print('Verified file selection and short prompts',counts,flush=True)


def cohorts():
    """Metadata and prompts only. The inference worker never loads reference strings."""
    obj=read(DATA)
    assert obj['earlier']==sha(field.HISTORY) and obj['field']==sha(field.DATA)
    excluded=set(read(field.HISTORY)['pcm'])
    a,x=earlier.rows()
    b,y=field.rows()
    c={v['key']:v for v in obj['recordings']}
    z=obj['swap']
    assert [len(k) for k in (a,b,c)]==[198,80,84] and paired(list(c.values()))==z
    assert set(obj['prompts'])==set(b)|set(c)
    old=read(A/'open_prompts.json')
    clips={**a,**b,**c}
    swap={**x,**y,**z}
    assert len(clips)==362 and set(clips)==set(swap)
    assert all(len({r[k] for r in clips.values()})==362 for k in ('wave','author','pcm','file'))
    assert len({r['id'] for r in list(b.values())+list(c.values())})==164
    for key,r in clips.items():
        if key in a:
            assert old[key]['other']==swap[key] and old[key]['initial']==r['stems']
            q=old[key]['questions']
        else:
            assert r['pcm'] not in excluded
            q=obj['prompts'][key]
        assert swap[swap[key]]==key and swap[key]!=key and swap[key][0]==key[0]
        assert len(q)==2 and len(set(r['stems']+q))==6 and all(q)
        r['prompts']=q
    return clips,swap


def references():
    clips,_=cohorts()
    first=read(A/'open_references.json')['answers']
    more=read(ANSWERS)
    assert more['train']==read(DATA)['train'] and len(more['labels'])==164
    out={k:first[k] if k[0]=='c' else more['labels'][k] for k in clips}
    assert all(len(pair)==2 and all(len(x)==3 and all(x) for x in pair) for pair in out.values())
    return out


def path(m,k,method):
    if k[0]=='c':return earlier.path(m,k,method)
    if k[0]=='f':return field.path(m,k,method)
    assert k[0]=='w' and method in ('adaptive','frame','opus')
    return ROOT/m/method/(k+'.bin')


def waves():
    streams=read(earlier.NAME)['files'].copy()
    streams.update(read(field.WAVES)['files'])
    streams.update(read(WAVES)['files'])
    return streams


def generate():
    import packet_opus as codec
    clips,_=cohorts()
    result={}
    for k,r in clips.items():
        if not k.startswith('w'):continue
        p=Path(r['path'])
        assert sha(p)==r['wave']
        x=codec.mono(p)
        codes={}
        for m,size in SIZES.items():
            raw=codec.pack(x,size)
            assert len(raw)==size
            put(path(m,k,'opus'),raw)
            y=codec.unpack(raw)
            assert len(y)==len(x)
            codes[m]=dict(file=digest(raw),pcm=digest(y.tobytes()),samples=len(y),size=size)
        result[k]=dict(wave=r['wave'],codes=codes)
    assert len(result)==84
    freeze(WAVES,dict(files=result,program=sha(A/'packet_opus.py'),version=codec.VERSION))


def verify(cache=False):
    c,_=cohorts()
    docs=waves()
    assert set(docs)==set(c)
    assert read(WAVES)['program']==sha(A/'packet_opus.py') and read(WAVES)['version']=='libopus 1.6.1'
    for k,v in docs.items():
        assert v['wave']==c[k]['wave']
        if cache:assert sha(Path(c[k]['path']))==v['wave']
        for m,n in SIZES.items():
            pkt=v['codes'][m]
            assert pkt['size']==n and abs(pkt['samples']-16000*c[k]['duration'])<=1.01
            if cache:
                f=path(m,k,'opus')
                assert f.stat().st_size==n and sha(f)==pkt['file']
    return sha(WAVES)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--make' in sys.argv:
        materialize()
        generate()
    refs=references()
    print('Paired human records',len(refs),'manifest',verify('--cache' in sys.argv))

"""Create a deterministic, validated paper / poster / code / score archive."""
import fcntl
import hashlib
import json
import os
import posixpath
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

P=Path(__file__).resolve().parent
B=P/'build'
ROOT=P.parents[2]
K=ROOT/'final_event_k4'
D=K/'coupling'
ARTICLE=P.relative_to(ROOT)
STUDY=D.relative_to(ROOT)
FOLDER='audio-memory'
NAME=FOLDER+'-study.zip'
sys.path.insert(0,str(D))
from prepare_run import inputs
from pairing import MODELS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def files():
    assert Path.cwd()==ROOT
    result=set(inputs(with_fits=True))
    result.update(x for x in STUDY.glob('*.md') if x.name!='LEARNING.md')
    result.update(STUDY.glob('*.json'))
    result.update([STUDY/'results.csv',STUDY/'events.jsonl'])
    for m in MODELS:
        src=STUDY/m
        result.update(src.glob('*.json'))
        result.update(src.glob('*.csv'))
        result.add(src/'precision.npz')
        for kind,n in [('test',80),('domestic',32)]:
            folder=src/kind
            completed=json.loads((folder/'complete.json').read_text())
            assert len(completed['files'])==n
            result.update(folder/name for name in completed['files'])
            result.add(folder/'complete.json')
    result.update(ARTICLE.glob('*.tex'))
    result.update(ARTICLE/f for f in (
        'study.pdf','study.bib','poster.pdf','build.sh','explorer.html','explorer.py',
        'explorer_template.html','make_tables.py','package.py','trace_data.py',
        'envelope.json','PRESENTATION.md','REPLAY.md','README.md'))
    result.update(ARTICLE.parent/f for f in ('cvpr.sty','ieeenat_fullname.bst'))
    payload={}
    for item in sorted(result):
        assert not item.is_absolute() and '..' not in item.parts and 'build' not in item.parts
        assert item.suffix not in ('.wav','.mp3','.flac','.safetensors','.log')
        if item.suffix=='.pt':
            assert item.stat().st_size<500000
        payload[str(item)]=item.read_bytes()
    # The entry also ships beside the paper so the release can rebuild itself.
    intro = (P/'archive_entry.md').read_text()
    payload[str(ARTICLE/'archive_entry.md')] = intro.encode()
    def root_link(match):
        return ']('+posixpath.normpath(str(ARTICLE/match[1]))+')'
    payload['README.md'] = re.sub(r'\]\(((?!https?://)[^)]+)\)',root_link,intro).encode()
    for name, raw in payload.items():
        if name.endswith('.md'):
            doc = raw.decode()
            assert '@@' not in doc, name
            for link in re.findall(r'\]\(([^)]+)\)',doc):
                if link.startswith(('https://','http://','#')):
                    continue
                target = posixpath.normpath(str(Path(name).parent/link.split('#')[0]))
                assert target in payload, (name, link)
        if name.endswith(('.tex','.md','.html')):
            for marker in (b'Internal proof only',b'Synthetic layout test',b'Page density test only',b'External evaluation pending'):
                assert marker not in raw, (name,marker)
    payload['SHA256SUMS']=''.join(f'{digest(v)}  {k}\n' for k,v in sorted(payload.items())).encode()
    return payload


def build_zip(path,content):
    with zipfile.ZipFile(path,'w') as stream:
        for name,value in sorted(content.items()):
            info=zipfile.ZipInfo(FOLDER+'/'+name,(2026,12,12,0,0,0))
            info.create_system=3
            info.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
            stream.writestr(info,value,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)


def run(proc,args,folder,log):
    out=B/f'package-{proc}.log'
    with out.open('wb') as stream:
        p=subprocess.Popen(['taskset','-c',os.environ.get('STUDY_CORES','0-3'),*args],
                           cwd=folder,stdout=stream,stderr=subprocess.STDOUT)
        print(proc,'pid',p.pid,'gpu none',file=log,end=' ',flush=True)
        code=p.wait()
        print('exit',code,file=log,flush=True)
    if code:
        print(out.read_text()[-1400:])
        raise RuntimeError(f'{proc} failed')


def page_comparison(folder,source,log):
    rendered=[]
    for name in (source,source+'-original'):
        run(name,['gs','-q','-dSAFER','-dBATCH','-dNOPAUSE','-sDEVICE=png16m',
                  '-r108' if source=='study' else '-r72','-dTextAlphaBits=4',
                  '-dGraphicsAlphaBits=4','-o',name+'-%02d.png',name+'.pdf'],folder,log)
        pics=sorted(folder.glob(name+'-[0-9][0-9].png'))
        rendered.append([digest(p.read_bytes()) for p in pics])
    assert rendered[0]==rendered[1] and rendered[0],source
    if source=='poster':
        assert len(rendered[0])==1
    print(source,'all pages identical',len(rendered[0]),file=log,flush=True)
    return rendered[0]


def numerical():
    out={STUDY/s for s in ('primary.json','counts.json','results.csv','execution.json','reference.json')}
    for m in MODELS:
        out.update(STUDY/m/f for f in (
            'summary.json','groups.csv','training_summary.json','domestic_summary.json',
            'domestic_groups.csv','source_change.json','precision.json'))
    out.update(ARTICLE.glob('*_rows.tex'))
    out.update([ARTICLE/'numbers.tex',ARTICLE/'trace.tex',ARTICLE/'explorer.html'])
    return sorted(out)


def clean_replay(archive,content,folder,log):
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(folder)
    out=folder/FOLDER
    run('hashes',['sha256sum','-c','SHA256SUMS'],out,log)
    folder_p=out/ARTICLE
    for stem in ['study','poster']:
        (folder_p/(stem+'.pdf')).rename(folder_p/(stem+'-original.pdf'))
    expected=numerical()
    for name in expected:
        (out/name).unlink()
    run('fresh',['bash','build.sh','replay'],folder_p,log)
    for f in expected:
        assert (out/f).read_bytes()==content[str(f)],str(f)
    proof={'checked_outputs':len(expected),'pages':{}}
    for stem in ['study','poster']:
        proof['pages'][stem]=page_comparison(folder_p,stem,log)
    # All immutable files must also survive a clean replay, including original evidence.
    for name,value in content.items():
        if name not in [str(ARTICLE/f) for f in ('study.pdf','poster.pdf')]:
            assert digest((out/name).read_bytes())==digest(value),name
    return proof


def main():
    assert __debug__
    os.chdir(ROOT)
    B.mkdir(exist_ok=True)
    isolated=B/'cpu-replay/bin'
    executable=(isolated if (isolated/'python3').is_file() else Path(sys.executable).parent)
    for key in ('PYTHONPATH','PYTHONOPTIMIZE'):
        os.environ.pop(key,None)
    os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(B),
                      PATH=str(executable)+os.pathsep+os.environ['PATH'])
    with (B/'.lock').open('a') as lock,tempfile.TemporaryDirectory(dir=B) as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tmp=Path(tmp)
        with (B/'package.log').open('w') as log:
            content=files()
            archive=tmp/NAME
            build_zip(archive,content)
            print('Packaged',len(content),'files. Testing from an empty folder.',flush=True)
            proof=clean_replay(archive,content,tmp,log)
            assert content==files()
            copy=tmp/'second.zip'
            build_zip(copy,content)
            assert archive.read_bytes()==copy.read_bytes()
            proof.update(archive=NAME,files=len(content),sha256=digest(archive.read_bytes()),
                deterministic=True,bytes=archive.stat().st_size,
                manuscript=digest((P/'study.pdf').read_bytes()),poster=digest((P/'poster.pdf').read_bytes()))
            archive.replace(P/NAME)
            proof_file=P/'release.json'
            proof_file.with_suffix('.part').write_text(json.dumps(proof,indent=2,sort_keys=True)+'\n')
            proof_file.with_suffix('.part').replace(proof_file)
            print('Verified',len(proof['pages']['study']),'paper pages, poster, explorer,',
                  proof['checked_outputs'],'regenerated files. SHA256',proof['sha256'])


if __name__=='__main__':
    main()

"""Rebuild and verify the combined study, code, scores and paper in isolation."""
import fcntl
import hashlib
import json
import os
import posixpath
import re
import runpy
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

P=Path(__file__).resolve().parent
B=P/'build'
ROOT=P.parents[2]
S=P.relative_to(ROOT)
K=Path('final_event_k4')
A=K/'reuse'
D=K/'coupling'
PRIOR=K/'paper/study'
FOLDER='audio-memory-reuse'
NAME=FOLDER+'.zip'
MODELS=('qwen','dasheng')
OTHER=('meralion','voxtral')


def digest(v):
    return hashlib.sha256(v).hexdigest()


def read(path):
    return json.loads(path.read_text())


def source_files(preflight):
    paths=set()
    for f,key in [('lock.json','prepared'),('family_lock.json','files')]:
        for name,h in read(A/f)[key].items():
            p=Path(name)
            assert digest(p.read_bytes())==h,str(p)
            paths.add(p)
            if p.name=='axis.pt':paths.add(p.with_name('audit.json'))
    paths.update(K/q for q in (
        'confirm/stats.py','evidence_scope/after_job.py','waveform_sha256.json','clips.json'))
    paths.update(Path('phase2/a-final-v1')/q for q in ('manifest.json','LICENSE-Clotho-AQA.txt'))
    allowed={'.py','.json','.md','.csv','.npz','.sh','.sha256','.jsonl','.gz','.txt'}
    paths.update(p for p in A.iterdir() if p.is_file() and p.suffix in allowed and p.name!='events.jsonl')
    for m in MODELS+OTHER:
        if preflight:
            if m in OTHER:continue
            paths.update(p for p in (A/m).glob('*') if p.is_file() and p.name in
                         ('frame_pca.json','frame_pca.npz','pilot_dev.json','development.json'))
            paths.update(p for folder in ('pilot','development') for p in (A/m/folder).iterdir()
                         if p.is_file() and p.suffix in {'.gz','.json'})
        else:
            paths.update(p for p in (A/m).rglob('*') if p.is_file() and p.suffix in allowed
                         and not any(x.startswith('.') for x in p.parts))
    paths.update(p for p in S.iterdir() if p.is_file() and p.name not in
        ('release.json','source-replay.json') and p.suffix in {'.md','.py','.sh','.tex','.bib','.pdf','.html','.json','.tpl'})
    if not preflight:
        paths.update(S/'tour'/name for name in (
            'README.md','build.py','start.tpl','start.html','tour.json','verify.py',
            'EXACT.md','exact.py','exact.json','check_distribution.py'))
        for p in (S/'reuse.pdf',S/'article.pdf',S/'poster.pdf',S/'explorer.html',A/'estimates.csv',
                  A/'run_events.jsonl',A/'execution.json',A/'scorecard.json'):
            assert p in paths,p
    return sorted(paths)


def files(preflight=False):
    assert Path.cwd()==ROOT
    old=runpy.run_path(str(PRIOR/'package.py'))
    payload=old['files']()
    del payload['SHA256SUMS'],payload['README.md']
    for p in source_files(preflight):
        assert p.is_file() and not p.is_absolute() and '..' not in p.parts
        assert 'build' not in p.parts and '__pycache__' not in p.parts
        assert p.suffix not in {'.wav','.ogg','.mp3','.flac','.safetensors','.log','.bin'}
        assert p.stat().st_size<64*2**20,(p,p.stat().st_size)
        data=p.read_bytes()
        if str(p) in payload:assert payload[str(p)]==data
        payload[str(p)]=data
    if not preflight:
        # The small ZIP is a generated artifact and may be absent in a clean clone.
        mini=S/'one-bit-check.zip'
        packed=runpy.run_path(str(S/'one_bit_package.py'))['build']()
        if mini.is_file():assert mini.read_bytes()==packed
        payload[str(mini)]=packed
    intro=(S/'archive_entry.md').read_text()
    def root_link(match):
        return ']('+posixpath.normpath(str(S/match[1]))+')'
    payload['README.md']=re.sub(r'\]\(((?!https?://)[^)]+)\)',root_link,intro).encode()
    if not preflight:
        for name,v in payload.items():
            if name.endswith('.md'):
                for href in re.findall(r'\]\(([^)]+)\)',v.decode()):
                    if href.startswith(('http://','https://','#','mailto:')):continue
                    dest=posixpath.normpath(str(Path(name).parent/href.split('#')[0]))
                    assert dest in payload,(name,href)
            if name.endswith(('.tex','.md','.html')):
                for marker in ('External evaluation pending','Internal proof only',
                               'Synthetic layout test','Page density test only','DEV ONLY'):
                    assert marker.encode() not in v,(name,marker)
    payload['SHA256SUMS']=''.join(f'{digest(v)}  {k}\n' for k,v in sorted(payload.items())).encode()
    return payload


def build_zip(path,content):
    with zipfile.ZipFile(path,'w') as stream:
        for name,value in sorted(content.items()):
            info=zipfile.ZipInfo(FOLDER+'/'+name,(2026,12,14,0,0,0))
            info.create_system=3
            info.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
            stream.writestr(info,value,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)


def run(task,cmd,where,log):
    stdout=B/f'package-{task}.log'
    with stdout.open('wb') as out:
        p=subprocess.Popen(['taskset','-c','0-3',*cmd],cwd=where,stdout=out,stderr=subprocess.STDOUT)
        print(task,'pid',p.pid,'gpu none',end=' ',file=log,flush=True)
        code=p.wait()
        print('exit',code,file=log,flush=True)
    if code:
        print(stdout.read_text()[-2400:])
        raise RuntimeError(task+' failed')


def outputs(source=False):
    artifacts=set(D/f for f in ('primary.json','counts.json','execution.json','results.csv','reference.json'))
    for m in MODELS:
        artifacts.update(D/m/q for q in (
            'summary.json','groups.csv','training_summary.json','domestic_summary.json',
            'domestic_groups.csv','source_change.json','precision.json'))
    artifacts.update(A/q for q in (
        'verdict_fsd.json','verdict_human.json','verdict_fsd_report.json','verdict_human_report.json',
        'word_agreement.json','reference_keys.json','name_shift.json','binding_effects.json','aggregate_check.json','key_volume.json','field_decision.json','reply_decision.json','natural_checks.json','digest_cost.json','progress_dev.json','plane_certificate.json','paired_read.json','anchor_results.json','anchor_offsets.json','rank_slots.json','threshold_ceilings.json','collections.json','total_checks.json','adaptive_errors.json','window_checks.json','screen_checks.json','audit_test.json','bounds_old.json','verified_plan.json','decisions.json','execution.json','crowd_decision.json',
        'open_decision.json','selector_results.json','storage.json','factor_checks.json','stability.json','vocabulary.json','orientation.json','position_checks.json','compact_checks.json','estimates.csv','scorecard.json'))
    for m in MODELS:
        artifacts.update(A/m/q for q in (
            'audit_count_dev.json','audit_count_test.json','observations.npz','results.json','bounds.json','calibration.json','calibration_extra.json',
            'robustness.json','controls.json','latency_summary.json','retention.json','recount.json',
            'overlap.json','length_counts.json','storage_counts.json','factor_counts.json','factor_results.json','small_latency.json','position_results.json','crowd_results.json','natural_results.json','field_results.json','reply_results.json','open_results.json','compact_comparison.json',
            'prefix_development.json','adaptive_development.json','total_results.json','slot_screen.json','trace/pool/results.json','trace/caption/results.json','trace/window_generated/results.json'))
        if (A/m/'trace/response/complete.json').is_file():
            artifacts.add(A/m/'trace/response/results.json')
        if (A/'prefix_confirm.json').is_file():
            artifacts.update(A/m/q for q in ('aggregate_bounds.json','aggregate_repeat.json','aggregate_novel.json','correctness.json','sessions.json'))
            artifacts.update([A/m/'prefix_results.json',A/'prefix_checks.json',
                              A/m/'suffix_development.json',A/m/'suffix_results.json',A/'suffix_checks.json'])
        if (A/'followup_plan.json').is_file():
            artifacts.update([A/m/'followup_results.json',A/'followup_checks.json',A/m/'pair_recovery.json'])
        if source:artifacts.update(A/m/p for p in ('local_records_rates.json','factor_audit_dev.json','factor_audit_test.json'))
    artifacts.add(A/"dasheng"/"device_results.json")
    artifacts.update(A/'qwen'/p for p in ('ordering.json','background_development.json','rank_cost.json'))
    if (A/'background_confirm.json').is_file():
        artifacts.update(A/'qwen'/p for p in ('background_results.json','rank_cost_test.json'))
    for m in OTHER:artifacts.add(A/m/'transfer.json')
    artifacts.update(S.glob('*_rows.tex'))
    artifacts.update(S/q for q in ('numbers.tex','first_numbers.tex','explorer.html','tour/start.html','one-bit-check.zip'))
    if source:artifacts.update([A/'source_audit.json',S/'waveform.json',S/'envelopes.json'])
    return sorted(artifacts)


def pages(folder,stem,log):
    hashes=[]
    for name in (stem,stem+'-original'):
        run(name,['gs','-q','-dSAFER','-dBATCH','-dNOPAUSE','-sDEVICE=png16m',
            '-r72' if stem=='poster' else '-r108','-dTextAlphaBits=4','-dGraphicsAlphaBits=4',
            '-o',name+'-%02d.png',name+'.pdf'],folder,log)
        hashes.append([digest(p.read_bytes()) for p in sorted(folder.glob(name+'-[0-9][0-9].png'))])
    assert hashes[0] and hashes[0]==hashes[1],stem
    if stem=='poster':assert len(hashes[0])==1
    return hashes[0]


def validate(archive,content,folder,log,mode):
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(folder)
    out=folder/FOLDER
    run('hashes',['sha256sum','-c','SHA256SUMS'],out,log)
    run('runtime',['python3','-c',
        'import sys,numpy;print(sys.executable,sys.version.split()[0],numpy.__version__)'],out,log)
    env=(B/'package-runtime.log').read_text().strip().split()
    proof={'python':env[-2],'numpy':env[-1]}
    if mode=='preflight':
        run('preflight',['bash','build.sh','preflight'],out/S,log)
        for path,value in content.items():
            assert (out/path).read_bytes()==value,path
        return proof
    local=mode=='source'
    if local:
        for p in (K/'clips',K/'cache/coupling',K/'cache/reuse',A/'build/opus'):
            assert p.is_dir() and not (out/p).exists()
            (out/p).parent.mkdir(exist_ok=True,parents=True)
            (out/p).symlink_to(p.resolve(),target_is_directory=True)
        (out/'.venv').symlink_to((ROOT/'.venv').resolve(),target_is_directory=True)
    for stem in ['reuse','article','poster']:
        (out/S/(stem+'.pdf')).rename(out/S/(stem+'-original.pdf'))
    expected=outputs(local)
    for p in expected:
        assert str(p) in content,p
        (out/p).unlink()
    run(mode,['bash','build.sh',mode],out/S,log)
    for p in expected:
        assert (out/p).read_bytes()==content[str(p)],str(p)
    if local:
        # The private player is built in isolation. Only its digest can travel.
        demo = out/S/'build/listening.html'
        assert demo.is_file() and not demo.is_symlink()
        proof['listening_sha256'] = digest(demo.read_bytes())
        if (B/'listening.html').exists():
            assert proof['listening_sha256'] == digest((B/'listening.html').read_bytes())
    proof.update(checked_outputs=len(expected),artifacts=list(map(str,expected)),pages={})
    for stem in ['reuse','article','poster']:
        proof['pages'][stem]=pages(out/S,stem,log)
    article=proof['pages']['article']
    full=proof['pages']['reuse']
    assert 8<=len(article)<len(full) and article==full[:len(article)]
    for name,v in content.items():
        if name not in (str(S/'poster.pdf'),str(S/'reuse.pdf'),str(S/'article.pdf')):
            assert (out/name).read_bytes()==v,name
    return proof


def main():
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    os.chdir(ROOT)
    mode=sys.argv[1] if len(sys.argv)>1 else 'replay'
    assert mode in ('replay','source','preflight')
    quick=mode=='preflight'
    B.mkdir(exist_ok=True)
    python=Path(sys.executable).parent
    if mode!='source':
        for base in (B,PRIOR/'build'):
            if (base/'cpu-replay/bin/python3').is_file():
                python=(base/'cpu-replay/bin').resolve()
                break
    for var in ('PYTHONPATH','PYTHONOPTIMIZE','PYTHONHOME'):
        os.environ.pop(var,None)
    os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
            MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
            TMPDIR=str(B),PATH=str(python)+os.pathsep+os.environ['PATH'])
    with (B/'.lock').open('a') as lock, tempfile.TemporaryDirectory(dir=B) as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        temp=Path(tmp)
        with (B/('package-'+mode+'-run.log')).open('w') as log:
            content=files(quick)
            archive=temp/NAME
            build_zip(archive,content)
            print('Checking',mode,len(content),'files and',archive.stat().st_size,'bytes',flush=True)
            proof=validate(archive,content,temp,log,mode)
            if quick:
                print('Isolated preflight passed.',proof)
                return
            assert content==files()
            copy=temp/'second.zip'
            build_zip(copy,content)
            assert archive.read_bytes()==copy.read_bytes()
            proof.update(archive=NAME,files=len(content),sha256=digest(archive.read_bytes()),
                deterministic=True,bytes=archive.stat().st_size,
                article=digest((P/'article.pdf').read_bytes()),
                manuscript=digest((P/'reuse.pdf').read_bytes()),poster=digest((P/'poster.pdf').read_bytes()))
            if mode=='source':
                assert proof['sha256']==read(P/'release.json')['sha256']==digest((P/NAME).read_bytes())
                proof_file=P/'source-replay.json'
            else:
                archive.replace(P/NAME)
                proof_file=P/'release.json'
            proof_file.with_suffix('.part').write_text(json.dumps(proof,sort_keys=True,indent=2)+'\n')
            proof_file.with_suffix('.part').replace(proof_file)
            print('Verified',len(proof['pages']['reuse']),'paper pages including',
                  len(proof['pages']['article']),'in the short edition, poster, explorer,',
                  proof['checked_outputs'],'regenerated files. SHA256',proof['sha256'])


if __name__=='__main__':main()

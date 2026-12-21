"""Create and check the small conditional certificate independently of the release."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

S=Path(__file__).resolve().parent
ROOT=S.parents[2]
A=ROOT/'final_event_k4/reuse'
B=S/'build'
ARCHIVE=S/'one-bit-check.zip'
PREFIX='check-audio-reuse/'
INTRO="""# A conditional check of question reuse

These four count tables and two Python files are sufficient to ask a benchmark
owner one yes/no question. The check has no answer key or measured old score.

With Python 3.10 and NumPy 2.2.6 run the following in the extracted folder.

    python3 one_bit.py .

The two models each have two cohorts of 128 and 64 source quartets. The
owner's rate pools old Matched original pair counts over both models and both
cohorts, with equal weight per quartet and model. Within every quartet average
both slots, both choices of the other source, two target prompts per slot,
two layouts and six fits. The old score must concern exactly these responses.

A positive reply to the printed question suffices for the original accuracy
conditions on all three fixed reads in every cell. A negative reply leaves
the result open. The conditions are a positive lower endpoint on the gain for
new pairs, a lower endpoint at least -5 percentage points on the change for
old pairs and a new single accuracy lower endpoint above 50 percent.
Both group and crossed intervals use 20,000 draws with fixed seeds.
The program checks this specific empirical rule. It cannot test the quality
of the source labels, the authenticity of the inputs or future performance.

The JSON counts are hex-encoded unsigned bytes. Decode into slots x 2 x 6 x 3
in row-major order. Adjacent slots belong to the same quartet. Axis two is
the two possible assignments in an unordered canonical order, shared across
methods. The next axis is writer fit. The statistics are new pairs, original
pairs and new single answers, each scaled to 32 units per fit and slot.
The full release contains the exporter, registered scores and all comparisons.

For an individual policy, evaluate a known score lower bound in whole percent.

    python3 aggregate_bound.py qwen/aggregate_novel.json selective --floor 30

This analysis was developed retrospectively. Its purpose is to let a reader
verify a decision from partially disclosed results. It assumes complementary
source substitutions. It does not imply personal data protection.
"""


def table_files():
    names=('aggregate_bound.py','one_bit.py')+tuple(
            f'{m}/aggregate_{c}.json' for m in ('qwen','dasheng') for c in ('repeat','novel'))
    files={name:(A/name).read_bytes() for name in names}
    files['README.md']=INTRO.encode()
    assert len(files)==7
    return files


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def build():
    values=table_files()
    values['SHA256SUMS']=''.join(f'{digest(v)}  {p}\n' for p,v in sorted(values.items())).encode()
    f=io.BytesIO()
    with zipfile.ZipFile(f,'w') as archive:
        for p,raw in sorted(values.items()):
            entry=zipfile.ZipInfo(PREFIX+p,date_time=(2026,12,15,0,0,0))
            entry.create_system=3
            entry.external_attr=0o100644<<16
            archive.writestr(entry,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    return f.getvalue()


def independent(raw,reference):
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONOPTIMIZE','PYTHONHOME')}
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='',
               OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    B.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=B) as name:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert set(z.namelist())=={PREFIX+k for k in (*table_files(),'SHA256SUMS')}
            z.extractall(name)
        root=Path(name)/PREFIX
        for line in (root/'SHA256SUMS').read_text().splitlines():
            key,filename=line.split('  ')
            assert key==digest((root/filename).read_bytes())
        p=subprocess.run([sys.executable,'-sB','one_bit.py','.','--json'],cwd=root,env=env,
                         stdout=subprocess.PIPE,check=True)
        q=json.loads(p.stdout)
        assert q==reference['proof']
        assert q['status']=='conditional' and reference['answer']
        assert reference['numerator']>=q['needed_units']
        print('Verified independent question',q['sufficient_percent'],q['denominator'],flush=True)


def main():
    raw=build()
    assert build()==raw
    test='--test' in sys.argv
    if test:
        reference=json.loads(Path(sys.argv[sys.argv.index('--test')+1]).read_bytes())
    else:reference=json.loads((A/'aggregate_check.json').read_bytes())
    if '--verify' in sys.argv:independent(raw,reference)
    target=B/'test-question.zip' if test else ARCHIVE
    temp=target.with_suffix('.part')
    temp.write_bytes(raw)
    temp.replace(target)
    print(target.name,len(raw),digest(raw),flush=True)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()

"""Save and verify the second waveform control at each of the four capacities."""
import json,os,time,sys,hashlib
from pathlib import Path
import numpy as np
from worker import K,A,C
from design import groups,MODELS,read,sha,locked
from sources import freeze,digest
from packet_opus import path,pack,mono,unpack,HEADER,VERSION,LIB,blocks


def main(audit):
    meta=A/'compact.json'
    previous=read(meta) if meta.exists() else None
    if audit:assert previous is not None
    caps={m:8*read(A/m/'frame_pca.json')['width'] for m in MODELS}
    job=dict(lock=locked(),pins={q:sha(A/q) for q in
            ('COMPACT_OPUS.md','packet_opus.py','compact_data.py','prepare_opus.sh','test_packet.py')},
             version=VERSION,lib_source=sha(LIB.parents[2]/'opus-1.6.1.tar.gz'),
             limits=caps,divisors=[1,2,4,8])
    assert job['lib_source']=='6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1'
    if previous is not None:assert previous['job']==job
    for m in MODELS:path(m,'',0,1).parent.mkdir(parents=True,exist_ok=True)
    files={}
    count=0
    then=time.monotonic()
    for key,clips in groups():
        if not key.startswith('familiar-'):continue
        group=[]
        for j,c in enumerate(clips[::2]):
            assert c['timing']=='seq' and sha(Path(c['path']))==c['wave']
            x=mono(c['path'])
            assert len(x)==164000
            one={}
            for m in MODELS:
                entries={}
                for div in job['divisors']:
                    f=path(m,key,j,div)
                    limit=caps[m]//div
                    if audit:z=f.read_bytes()
                    else:
                        z=pack(x,limit)
                        if f.exists():assert f.read_bytes()==z
                        else:
                            tmp=f.with_suffix('.part')
                            tmp.write_bytes(z)
                            tmp.replace(f)
                    assert len(z)==limit
                    n,skip=HEADER.unpack_from(z)
                    assert n==len(x) and skip==104
                    sizes=list(blocks(len(z),n,skip))
                    y=unpack(z)
                    assert len(y)==len(x) and np.isfinite(y).all()
                    rec=dict(size=limit,source=c['wave'],packet=digest(z),pcm=digest(y.tobytes()),
                        frames=len(y),lookahead=skip,parts=len(sizes),packet_sizes=[min(sizes),max(sizes)])
                    if previous:assert previous['groups'][key][j][m][str(div)]==rec
                    entries[str(div)]=rec
                    count+=1
                one[m]=entries
            group.append(one)
        files[key]=group
        if len(files)==1 or len(files)%10==0:print('groups',len(files),'packets',count,'seconds',round(time.monotonic()-then,2),flush=True)
    assert len(files)==80 and count==2560
    freeze(meta,dict(job=job,groups=files,records=count))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main('--audit' in sys.argv)

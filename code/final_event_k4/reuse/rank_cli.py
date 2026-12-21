"""Prepare a reusable reference cutoff for a question, then use it on saved files."""
import argparse
from contextlib import redirect_stdout
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import rank_stop
import sys
from archive_cli import A,K,SEEDS,B,SPOOL,start,inspect
from worker import D
from design import read,sha
from background import N,ORDER,BYTES

VERSION='qwen-background-v1'


def canonical(v):
    return json.dumps(v,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode()


def digest(v):return hashlib.sha256(canonical(v)).hexdigest()


def identity(seed,codec):
    info=D/'qwen/fit'/str(seed)/'matched.json'
    bank=A/'qwen/frame_pca.npz' if codec=='frame' else A/'adaptive.py'
    return digest([VERSION,read(info)['checkpoint'],sha(bank),
                   read(D/'fit_design.json')['revisions']['qwen'],sha(A/'reader.py')])


def spec(question,seed,layout,codec):
    if not isinstance(question,str) or not question.strip():raise ValueError('Give a nonempty question.')
    if type(seed) is not int or seed not in SEEDS or layout not in ['A','B']:
        raise ValueError('Invalid writer or choice of yes option.')
    if codec not in ('frame','adaptive'):
        raise ValueError('Use a full-size Frame or adaptive Qwen record.')
    return dict(format=VERSION,question=question,seed=seed,yes_option=layout,
                codec=codec,model='qwen',configuration=identity(seed,codec))


def profile(params,bank,cut):
    if len(bank)!=N or len(set(bank))!=N:
        raise ValueError('Supply exactly 31 distinct background files.')
    raw=dict(**params,reference_digest=digest(sorted(bank)),references=N,order=ORDER,cutoff=float(cut))
    return dict(**raw,checksum=digest(raw))


def check_profile(data):
    body=data.copy()
    if body.pop('checksum',None)!=digest(body):raise ValueError('The reference profile has changed.')
    if not re.fullmatch(r'[0-9a-f]{64}',body.pop('reference_digest','')):
        raise ValueError('Invalid reference digest.')
    if body.pop('order')!=ORDER or body.pop('references')!=N:raise ValueError('Wrong sample size or order.')
    threshold=body.pop('cutoff')
    if type(threshold) not in (int,float) or not math.isfinite(threshold):
        raise ValueError('Invalid threshold.')
    want=spec(body['question'],body['seed'],body['yes_option'],body['codec'])
    if want!=body:raise ValueError('The writer, code or model has changed.')
    return body,threshold


def request(settings,entries,once=False):
    for row in entries:
        if row['codec']!=settings['codec'] or row['bytes']!=BYTES:
            raise ValueError('Use the same full-size Qwen codec throughout.')
    (K/'tmp').mkdir(exist_ok=True)
    B.mkdir(exist_ok=True)
    SPOOL.mkdir(parents=True,exist_ok=True)
    name='request_'+secrets.token_hex(8)
    ctrl=SPOOL/(name+'.json')
    output=SPOOL/(name+'.result')
    try:
        with ctrl.open('xb') as f:
            f.write(canonical(dict(settings=settings,inputs=entries,once=once)))
        with (A/'.lock').open('a') as owner:
            fcntl.flock(owner,fcntl.LOCK_EX)
            with redirect_stdout(sys.stderr):
                start(owner,'rank_worker','qwen',[name],name)
        result=read(output)
        if once:
            rank_stop.verify(result['rows'],N,ORDER)
            entries=entries[:len(result['rows'])]
        if result['settings']!=settings or [r['sha256'] for r in result['rows']]!=[r['sha256'] for r in entries]:
            raise ValueError('A record changed during inference.')
        return result
    finally:
        ctrl.unlink(missing_ok=True)
        output.unlink(missing_ok=True)


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(required=True,dest='action')
    create=commands.add_parser('rank-fit',help='Use 31 full-size files for one question.')
    apply=commands.add_parser('rank-ask',help='Read one or more unrelated records using a saved profile.')
    for c in (create,apply):
        c.add_argument('model',choices=('qwen',))
        c.add_argument('profile',type=Path)
    once=commands.add_parser('rank-once',help='Read one target then stop when its rank decision is fixed.')
    once.add_argument('model',choices=('qwen',))
    once.add_argument('target',type=Path)
    for c in (create,once):
        c.add_argument('question')
        c.add_argument('files',nargs='+',type=Path,help='31 distinct background records')
        c.add_argument('--seed',choices=SEEDS,type=int,default=17)
        c.add_argument('--yes-last',action='store_true')
    apply.add_argument('files',nargs='+',type=Path)
    args=p.parse_args()
    if args.action!='rank-ask' and len(args.files)!=N:p.error('Supply exactly 31 background files.')
    if args.action=='rank-fit' and (args.profile.exists() or args.profile.is_symlink()):
        p.error('The output profile already exists.')
    if args.action=='rank-ask' and not args.profile.is_file():p.error('Cannot open the profile.')
    return args


def main():
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    args=parse()
    entries=[inspect('qwen',p) for p in args.files]
    if args.action!='rank-ask':
        settings=spec(args.question,args.seed,'B' if args.yes_last else 'A',entries[0]['codec'])
        hashes=[r['sha256'] for r in entries]
        if len(set(hashes))!=N:raise ValueError('Use 31 distinct background recordings.')
        if args.action=='rank-once':
            target=inspect('qwen',args.target)
            if target['sha256'] in hashes:raise ValueError('Keep the target out of the reference bank.')
            z=request(settings,[target,*entries],once=True)
            decision=rank_stop.verify(z['rows'],N,ORDER)
            return dict(**settings,**decision,**z['rows'][0],reader_ms=z['elapsed_ms'],
                        references=N,order=ORDER,reference_bytes=BYTES*N,
                        reference_digest=digest(sorted(hashes)),ordered_digest=digest(hashes))
        z=request(settings,entries)
        cut=sorted(v['yes_margin'] for v in z['rows'])[ORDER-1]
        data=profile(settings,hashes,cut)
        check_profile(data)
        raw=canonical(data)+b'\n'
        args.profile.parent.mkdir(exist_ok=True,parents=True)
        with args.profile.open('xb') as f:f.write(raw)
        return dict(profile=str(args.profile),profile_bytes=len(raw),reference_bytes=N*BYTES,
                reference_reads=N,reader_ms=z['elapsed_ms'],**data)
    data=read(args.profile)
    settings,cut=check_profile(data)
    result=request(settings,entries)
    answers=[]
    for entry,row in zip(entries,result['rows'],strict=True):
        offset=row['yes_margin']-cut
        answers.append(dict(record=entry['record'],**row,above_cutoff=offset,
                           answer='yes' if offset>0 else 'no'))
    return dict(profile=str(args.profile),cutoff=cut,profile_bytes=args.profile.stat().st_size,
        **settings,reference_reads=0,reader_ms=result['elapsed_ms'],answers=answers)


if __name__=='__main__':
    os.umask(0o077)
    print(json.dumps(main(),ensure_ascii=False,allow_nan=False,indent=2))

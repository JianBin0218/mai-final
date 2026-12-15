"""Interactive, guarded front end. The write command never accepts a question."""
import argparse
import hashlib
import os
import json
import secrets
import sys
import fcntl
from pathlib import Path
from dispatch import B,A,K,start
from capacity import size,selected,check,reduce_record,DIVISORS,transcode,position_rule

MODELS=('qwen','dasheng')
RULES=('policy','direct','rebind','calibrated','selected')
SEEDS=(17,23,41,53,67,79)
SPOOL=K/'cache/reuse/requests'


def parse():
    ap=argparse.ArgumentParser(description='Create an audio record or ask independent questions about a record.')
    commands=ap.add_subparsers(required=True,dest='action')
    w=commands.add_parser('write',help='encode a recording without a question')
    r=commands.add_parser('ask',help='answer from the saved record only')
    stream=commands.add_parser('selective',help='read half of a progressive file and request the suffix only when needed')
    v=commands.add_parser('inspect',help='verify a record on CPU without loading a model')
    t=commands.add_parser('reduce',help='shrink a saved record on CPU without listening again')
    b=commands.add_parser('arrange',help='reorder a full adaptive packet for progressive reads on CPU')
    b.add_argument('--order',choices=('planes','whole'),default='planes')
    u=commands.add_parser('invert',help='recover the exact original adaptive packet from a full stream')
    h=commands.add_parser('prefix',help='read a shorter prefix of a progressive file on CPU')
    h.add_argument('--divisor',type=int,choices=(2,4,8),required=True)
    for c in (w,r,v,t,b,u,h,stream):
        c.add_argument('model',choices=MODELS)
        c.add_argument('record',type=Path)
    stream.add_argument('questions',nargs='+',help='one or more independent binary questions')
    stream.add_argument('--seed',type=int,choices=SEEDS,default=17)
    stream.add_argument('--yes-last',action='store_true')
    stream.add_argument('--cache',choices=('fixed','switch'),
                        help='retain bytes between prompts. Start each on half (fixed) or use a full cache directly (switch)')
    stream.add_argument('--word',help='finish a cached session with one short generation prompt on the whole file')
    for c in (b,u,h):c.add_argument('output',type=Path)
    w.add_argument('audio',type=Path)
    w.add_argument('--codec',choices=('frame','adaptive'),default='frame',
                   help='use the training basis or store directions specific to this recording')
    t.add_argument('output',type=Path)
    t.add_argument('--codec',choices=('frame','factor'),default='frame',
                   help='retain channels or fit the two low-rank factors of this recording')
    r.add_argument('--positions',choices=('full','selected','4','16'),default='full',
                   help='acoustic input positions for the full-size binary policy')
    for c in (w,t):
        c.add_argument('--divisor',choices=(*map(str,DIVISORS),'selected'),
            default='1' if c==w else None,help='divide full bytes. Reduction defaults to the frozen size for Frame and 8 for Factor')
    r.add_argument('questions',nargs='+',help='English questions, each asked independently')
    r.add_argument('--format',choices=('binary','word'),default='binary',
                   help='A/B yes or no, or a short greedy answer without choices')
    r.add_argument('--rule',choices=RULES,help='defaults to policy for binary and direct for word')
    r.add_argument('--seed',type=int,choices=SEEDS,default=17)
    r.add_argument('--yes-last',action='store_true',help='put no first and yes second')
    opt=ap.parse_args()
    if opt.action=='selective' and opt.word is not None:
        if not opt.cache:ap.error('Use --cache fixed or --cache switch with --word.')
        if not opt.word.strip():ap.error('Provide a nonempty generation question.')
    if opt.action=='ask':
        if opt.rule is None:opt.rule='direct' if opt.format=='word' else 'policy'
        if opt.format=='word' and (opt.rule=='calibrated' or opt.yes_last):ap.error('Word answers do not use A/B options.')
    if opt.action in ('write','reduce'):
        if opt.action=='reduce':
            if opt.divisor is None:opt.divisor='8' if opt.codec=='factor' else 'selected'
            if opt.codec=='factor' and opt.divisor in ('1','selected'):ap.error('Factor has divisors 2, 4 or 8.')
        if opt.action=='write' and opt.codec=='adaptive' and opt.divisor=='selected':
            ap.error('No frozen adaptive divisor. Give 1, 2, 4 or 8.')
        opt.divisor=selected(opt.model)[1] if opt.divisor=='selected' else int(opt.divisor)
    if hasattr(opt,'output') and (opt.output.exists() or opt.output.is_symlink()):
        ap.error('The destination already exists.')
    if opt.action=='write':
        if opt.codec=='frame':del opt.codec
        if opt.record.exists() or opt.record.is_symlink():ap.error('The destination already exists.')
        if not opt.audio.is_file():ap.error('Cannot open audio input.')
    else:
        if not opt.record.is_file():ap.error('Cannot find the record.')
        if opt.action in ('ask','selective') and any(not q.strip() for q in opt.questions):ap.error('An empty question cannot be scored.')
    return vars(opt)


def inspect(m,path):
    width=4096 if m=='qwen' else 3584
    if path.stat().st_size>width*8:raise ValueError('Record exceeds the byte limit.')
    data=path.read_bytes()
    from adaptive import TAG,layout
    import progressive
    if data[:2] in progressive.TAGS.values():
        header=progressive.describe(data,width)
        header['codec']='progressive'
        del header['bytes']
    elif data[:2]==TAG:
        header=layout(data,width)[0]
        header.update(codec='adaptive',divisor=8*width//len(data))
        del header['bytes']
    else:
        header=check(m,data)
    return dict(model=m,record=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),**header)


def main():
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    request=parse()
    m=request['model']
    if request['action']=='inspect':return inspect(m,request['record'])
    if request['action'] in ('arrange','invert','prefix'):
        import progressive as pc
        width=4096 if m=='qwen' else 3584
        src=request['record']
        n=src.stat().st_size
        if n not in [8*width//i for i in pc.DIVISORS]:
            raise ValueError('Invalid record length.')
        if request['action']=='prefix':
            count=8*width//request['divisor']
            if count>=n:raise ValueError('Choose a strictly shorter prefix.')
            with src.open('rb',buffering=0) as f:raw=f.read(count)
            if len(raw)!=count:raise ValueError('Short read.')
            pc.describe(raw,width)
        elif request['action']=='arrange':
            raw=pc.permute(src.read_bytes(),width,request['order'])
        else:raw=pc.original(src.read_bytes(),width)
        dest=request['output']
        dest.parent.mkdir(exist_ok=True,parents=True)
        with dest.open('xb') as f:f.write(raw)
        return inspect(m,dest)
    if request['action']=='reduce':
        before=inspect(m,request['record'])
        if before['codec']!='frame':raise ValueError('This reduction acts on Frame records only. Use prefix on progressive files.')
        if request['divisor']<=before['divisor']:raise ValueError('Choose a strictly smaller output size.')
        shrink=transcode if request['codec']=='factor' else reduce_record
        raw=shrink(m,request['record'].read_bytes(),request['divisor'])
        out=request['output']
        out.parent.mkdir(exist_ok=True,parents=True)
        with out.open('xb') as f:f.write(raw)
        return inspect(m,out)
    if request['action']=='ask':
        info=inspect(m,request['record'])
        if request['positions']!='full' and (request['format']!='binary' or request['rule']!='policy'):
            raise ValueError('Shortened reads use the fixed binary policy.')
        if info['codec'] in ('adaptive','progressive'):
            if request['positions']!='full' or request['rule'] in ('calibrated','selected'):
                raise ValueError('Use full positions and the policy, direct or rebind reader for an adaptive file.')
            request['codec']=info['codec']
        request['positions']=position_rule(m,request['positions'],info)
        if request['rule']=='selected' and (info['codec']!='frame' or selected(m)[1]!=info['divisor']):
            raise ValueError('This rule requires the size chosen on the development set.')
        if request['rule']=='calibrated' and info['divisor']!=1:
            raise ValueError('Two-offset calibration was fitted on full-size archives only.')
        request['sha256']=info['sha256']
    if request['action']=='selective':
        # Inspection and hashing of the full file here would defeat selective retrieval.
        from suffix import LENGTH
        st=request['record'].stat()
        if st.st_size!=LENGTH[m]:raise ValueError('Use a full-size progressive record in planes order.')
        request['file_id']=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
    (K/'tmp').mkdir(exist_ok=True)
    B.mkdir(exist_ok=True)
    SPOOL.mkdir(parents=True,exist_ok=True)
    job='request_'+secrets.token_hex(8)
    control=SPOOL/(job+'.json')
    output=SPOOL/(job+'.result')
    try:
        control.write_text(json.dumps(request,default=str))
        # Only the random job token is added to the device event log.
        with (A/'.lock').open('a') as owner:
            fcntl.flock(owner,fcntl.LOCK_EX)
            from contextlib import redirect_stdout
            with redirect_stdout(sys.stderr):
                task={'adaptive':'adaptive_worker','progressive':'prefix_worker'}.get(request.get('codec'),'archive_worker')
                if request['action']=='selective':
                    task='session_worker' if request['cache'] else 'suffix_worker'
                start(owner,task,m,[job],job)
        return json.loads(output.read_text())
    finally:
        control.unlink(missing_ok=True)
        output.unlink(missing_ok=True)


if __name__=='__main__':
    os.umask(0o077)
    print(json.dumps(main(),ensure_ascii=False,indent=2))

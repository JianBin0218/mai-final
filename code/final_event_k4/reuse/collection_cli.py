"""Pack, verify or ask one indexed row using its included shared transformation."""
import argparse
from contextlib import redirect_stdout
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
from archive_cli import SEEDS,MODELS,B,A,K,SPOOL,start
from collection import save_collection,audit,extract,digest_file,digest_input


def parse():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(required=True,dest='action')
    p=commands.add_parser('collect',help='Pack existing records with the projection columns actually used.')
    v=commands.add_parser('catalog',help='Verify and count the entire file on CPU.')
    r=commands.add_parser('query',help='Ask independent questions about one row.')
    for c in (p,v,r):
        c.add_argument('model',choices=MODELS)
        c.add_argument('collection',type=Path)
    p.add_argument('paths',type=Path,nargs='+',help='Records in the desired order')
    r.add_argument('index',type=int,help='Zero-based row number')
    r.add_argument('questions',nargs='+')
    r.add_argument('--format',choices=['binary','word'],default='binary')
    r.add_argument('--rule',choices=['policy','direct','rebind'])
    r.add_argument('--seed',type=int,choices=SEEDS,default=17)
    r.add_argument('--yes-last',action='store_true')
    opt=parser.parse_args()
    if opt.action=='query':
        if opt.rule is None:opt.rule='direct' if opt.format=='word' else 'policy'
        if opt.format=='word' and opt.yes_last:parser.error('Word answers have no option layout.')
        if any(not q.strip() for q in opt.questions):parser.error('Please specify a nonempty question.')
    return vars(opt)


def main():
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    job=parse()
    m,path=job['model'],job['collection']
    if job['action']=='collect':return save_collection(m,job['paths'],path)
    if job['action']=='catalog':
        with path.open('rb') as f:info=audit(m,f)
        return dict(model=m,path=str(path),sha256=digest_file(path),**info)
    raw,bank,info,h=extract(m,path,job['index'])
    job.update(positions='full',input=digest_input(raw,bank))
    token='request_'+secrets.token_hex(8)
    (K/'tmp').mkdir(exist_ok=True)
    B.mkdir(exist_ok=True)
    SPOOL.mkdir(parents=True,exist_ok=True)
    spec=SPOOL/(token+'.json')
    reply=SPOOL/(token+'.result')
    try:
        with spec.open('x') as f:json.dump(job,f,default=str)
        with (A/'.lock').open('a') as mutex:
            fcntl.flock(mutex,fcntl.LOCK_EX)
            with redirect_stdout(sys.stderr):start(mutex,'collection_worker',m,[token],token)
        result=json.loads(reply.read_text())
        assert result['row_sha256']==hashlib.sha256(raw).hexdigest()
        assert result['index']==job['index'] and result['axes']==info['axes']
        return result
    finally:
        spec.unlink(missing_ok=True)
        reply.unlink(missing_ok=True)


if __name__=='__main__':
    os.umask(0o077)
    print(json.dumps(main(),ensure_ascii=False,indent=2))

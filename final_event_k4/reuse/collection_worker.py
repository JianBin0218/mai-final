"""A fresh model process. Load one indexed row plus the enclosed basis only."""
from worker import C,load_model,check_guard
check_guard()
import hashlib
import sys
import json
import torch
from collection import extract,restored,digest_input
from archive_worker import predict
from design import read


@torch.no_grad()
def main(m,token):
    assert token.startswith('request_') and token.isidentifier()
    folder=C/'requests'
    job=read(folder/(token+'.json'))
    assert job['model']==m and job['action']=='query' and 'audio' not in job
    i=job['index']
    raw,matrix,info,h=extract(m,job['collection'],i)
    assert job['input']==digest_input(raw,matrix)
    x=load_model(m)
    bank={k:torch.from_numpy(v).to(x.device) for k,v in restored(matrix).items()}
    result=predict(x,bank,m,job,raw)
    response=dict(model=m,index=i,axes=info['axes'],bytes=len(raw),collection_bytes=info['total_bytes'],
                  row_sha256=hashlib.sha256(raw).hexdigest(),**result)
    with (folder/(token+'.result')).open('x') as out:json.dump(response,out,allow_nan=False)


if __name__=='__main__':main(*sys.argv[1:])

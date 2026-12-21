"""Run follow-ups requiring the same bytes on their original encoding device."""
import fcntl
import json
import os
import select
import sys
import dispatch


def source(m):
    events=dispatch.A/'events.jsonl'
    if not events.is_file():events=dispatch.A/'run_events.jsonl'
    rows=[json.loads(line) for line in events.read_text().splitlines()]
    encoded=[e for e in rows if e['task']=='crowd_score' and e['args']==['encode'] and
             e['model']==m and e['action']=='exit' and e['rc']==0]
    assert len(encoded)==1
    e=encoded[0]
    info=json.loads((dispatch.A/m/'crowd_encode/complete.json').read_text())
    assert info['model']==m and info['device']==e['device'] and len(info['files'])==473
    return e


class Busy(Exception):
    pass


def admit(e,modern,minimum):
    assert modern==(e['runtime']=='cu130')
    cards=dispatch.query('gpu',['index','uuid','name','memory.free','memory.total','compute_cap','utilization.gpu'])
    chosen=[c for c in cards if c['uuid']==e['uuid']]
    if len(chosen)!=1:raise RuntimeError('Original device is not visible on this host.')
    card=chosen[0]
    assert card['name']==e['device']
    assert card['compute_cap'] in (('12.0','8.6','8.9') if modern else ('8.6','8.9'))
    clients=dispatch.query('compute-apps',['gpu_uuid','pid'])
    ours={int(c['pid']) for c in clients if dispatch.own(c['pid'])}
    if not ours and int(card['memory.free'])>=minimum:return card
    pids=ours or {int(c['pid']) for c in clients if c['gpu_uuid']==card['uuid']}
    if not pids:raise RuntimeError('Insufficient device memory with no process to wait on.')
    raise Busy(pids)


def positions(m):
    events=dispatch.A/'events.jsonl'
    if not events.is_file():events=dispatch.A/'run_events.jsonl'
    rows=[json.loads(line) for line in events.read_text().splitlines()] if events.is_file() else []
    result=json.loads((dispatch.A/m/'positions_dev/complete.json').read_text())
    matches=[e for e in rows if e['task']=='position_score' and e['args']==['dev'] and
             e['model']==m and e['action']=='exit' and e['rc']==0]
    if not matches and dispatch.Path('replication.json').is_file():
        # The replication package retains development outputs but no test jobs.
        # Prefer the archived GPU model when present. Validation always checks
        # all 128 regenerated packets against the frozen development hashes.
        cards=dispatch.query('gpu',['index','uuid','name'])
        same=[c for c in cards if c['name']==result['device']]
        if not same:
            print('Development GPU type unavailable. Packet identity will still be required.',flush=True)
            return None
        return dict(uuid=same[0]['uuid'],device=result['device'],
                    runtime='cu130' if '+cu130' in result['torch'] else 'venv')
    dev,=matches
    assert result['job']['model']==m and result['device']==dev['device'] and len(result['files'])==32
    return dev


def run(m,token,marker,task,args):
    os.environ['REUSE_TORCH']='modern' if marker['runtime']=='cu130' else 'venv'
    dispatch.choose=lambda modern,minimum:admit(marker,modern,minimum)
    print('Require original device',marker['uuid'],marker['runtime'],flush=True)
    while True:
        try:
            with (dispatch.A/'.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                dispatch.start(lock,task,m,args,token)
            return
        except Busy as waiting:
            # Both file locks are released. Block on a kernel process-exit event.
            handles=[]
            poll=select.poll()
            try:
                for pid in waiting.args[0]:
                    try:handle=os.pidfd_open(pid)
                    except ProcessLookupError:break
                    handles.append(handle)
                    poll.register(handle,select.POLLIN)
                else:poll.poll()
            finally:
                for handle in handles:os.close(handle)


if __name__=='__main__':
    assert os.sched_getaffinity(0)<=set(range(4)) and __debug__
    token,m,*extra=sys.argv[1:]
    assert extra in ([],['positions'])
    marker=positions(m) if extra else source(m)
    if token=='verify':print(marker['uuid'] if marker else 'automatic')
    elif extra and marker is None:
        with (dispatch.A/'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            dispatch.start(lock,'position_time',m,[],token)
    elif extra:run(m,token,marker,'position_time',[])
    else:run(m,token,marker,'open_score',['baseline'])

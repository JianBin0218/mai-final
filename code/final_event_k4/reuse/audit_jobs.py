"""Read the append-only launch log. Keep one snapshot fixed for the released study."""
import sys,json,os,collections,hashlib
from pathlib import Path
from datetime import datetime
from worker import A
import checkpoint
from sources import read,sha,save,freeze


def resumed_files(rows,complete):
    checks=[]
    for path in sorted(A.glob('resume_*.json')):
        data=read(path)
        job=data['event']
        assert job in rows and job['action']=='exit' and job['rc']!=0
        assert data['lock']==sha(A/'lock.json') and job['task']=='score' and job['args']==['decode']
        records=A/job['model']
        assert sha(records/'encode/complete.json')==data['previous']
        folder=records/'decode'
        finished=data['completed']
        cfg=read(A/'lock.json')
        assert set(finished)=={k+'.json.gz' for k in cfg['groups'][:len(finished)]}
        assert data['next_group']==cfg['groups'][len(finished)]
        for name,h in finished.items():assert sha(folder/name)==h
        if complete:
            final=read(folder/'complete.json')['files']
            assert all(final[k]==v for k,v in finished.items())
            attempts=[x for x in rows[rows.index(job)+1:] if x['action']=='start' and
                      all(job[k]==x[k] for k in ('model','task','args'))]
            assert attempts and job['script']==attempts[0]['script']
            assert datetime.fromisoformat(job['utc'])<=datetime.fromisoformat(data['utc'])<=datetime.fromisoformat(attempts[0]['utc'])
        checks.append(dict(snapshot=path.name,sha256=sha(path),files=len(finished),next_group=data['next_group']))
    return checks


def verify(rows,complete):
    jobs=[]
    active=None
    prior=None
    by_job=set()
    coverage=collections.Counter()
    for e in rows:
        t=datetime.fromisoformat(e['utc'])
        assert t.tzinfo and (not prior or t>=prior)
        prior=t
        assert e['min_free_mib']<=e['free_mib'] and e['pool_mib']+2400<=e['min_free_mib']
        assert str(e['gpu']).isdigit() and e['uuid'].startswith('GPU-')
        if e['action']=='start':
            assert active is None,('Two overlapping jobs',active,e)
            key=(e['name'],e['model'],e['task'],tuple(e['args']))
            assert key not in by_job
            by_job.add(key)
            active=e
            continue
        assert e['action']=='exit' and active is not None
        for k,v in active.items():
            if k not in ('action','utc'):assert e[k]==v,(k,e[k],v)
        elapsed=(t-datetime.fromisoformat(active['utc'])).total_seconds()
        assert elapsed>0.
        f=A/(e['task']+'.py')
        verified=f.is_file() and sha(f)==e['script']
        jobs.append(dict(utc=active['utc'],end=e['utc'],seconds=elapsed,token=e['name'],model=e['model'],
            task=e['task'],args=e['args'],card=e['gpu'],uuid=e['uuid'],pid=e['pid'],rc=e['rc'],
            current_source=verified))
        if e['rc']==0:
            task=e['task']
            args=e['args']
            if task=='reserve_entry':
                from reserve_entry import entry
                assert verified and len(args)>0
                task,*args=args
                locked=entry(task,args)
                jobs[-1]['underlying']=dict(program=locked.name,sha=sha(locked))
            coverage[task,e['model'],tuple(args)]+=1
        active=None
    if complete:
        assert active is None
        for m in ('qwen','dasheng'):
            for task,stages in [('score',['encode','decode']),('crowd_score',['encode','decode']),('nat_score',['write','read','opus']),
                                ('field_score',['write','read','opus']),('reply_score',['write','read','opus']),
                                ('total_run',['read','time']),('position_score',['dev','test']),('factor_score',['dev','test']),('controls',['rates','opus']),('open_score',['read','baseline'])]:
                for stage in stages:assert coverage[task,m,(stage,)]==1,(task,m,stage)
            for task in ('extract','pilot','development','smoke','budget_dev','latency','small_time','compact_score','position_time','slot_pilot','trace_pilot','caption_pilot','window_pilot','collection_worker','adaptive_pilot','anchor_fit'):
                assert any(t==task and name==m for t,name,stage in coverage),task
            # The short-answer waveform baseline must reproduce the original encoding bits.
            def device(task,arg):
                hit=[e for e in rows if e['action']=='exit' and not e['rc'] and e['model']==m
                     and e['task']==task and e['args']==[arg]]
                assert len(hit)==1
                return hit[0]['uuid'],hit[0]['runtime']
            assert device('open_score','baseline')==device('crowd_score','encode')
            for phase in ('write','read','opus'):
                assert device('reply_score',phase)==device('field_score','write')
            from position_archive import verify as verify_timing_packets
            verify_timing_packets(m)
            assert device('factor_score','dev')==device('position_score','dev')
            assert not any(e['name']=='postime02' for e in rows)
            runs=[e for e in rows if e['action']=='exit' and not e['rc'] and
                  e['task'] in ('position_time','position_retime') and e['model']==m]
            assert [(e['task'],e['args']) for e in runs]==[('position_time',[]),('position_retime',[])]
            assert all(e['script']==sha(A/(e['task']+'.py')) for e in runs)
            assert runs[0]['uuid']!=device('position_score','dev')[0]
            assert runs[1]['runtime']==runs[0]['runtime']==device('position_score','dev')[1]
            assert {e['uuid'] for e in rows if e['task']=='position_retime'}=={runs[1]['uuid']}
            from position_report import batch
            _,_,packets=batch(m,'dev')
            excluded=read(A/m/'position_cross_device.json')
            chosen=read(A/m/'position_timing.json')
            assert excluded['hardware']==runs[0]['device'] and chosen['hardware']==runs[1]['device']
            assert len(packets)==len(excluded['measurements'])==len(chosen['measurements'])==128
            for k in ('index','wave','layout','question','order'):
                assert [z[k] for z in excluded['measurements']]==[z[k] for z in chosen['measurements']]
            assert packets==[z['packet'] for z in chosen['measurements']]
            assert sum(row['packet']!=key for row,key in zip(excluded['measurements'],packets))==(
                2 if m=='qwen' else 6)
            if (A/'prefix_confirm.json').exists():
                for step in ('prefix','wave'):
                    assert coverage['prefix_score',m,(step,)]==1
            if (A/m/'suffix_example.json').is_file():
                assert sum(c for (task,model,_),c in coverage.items() if task=='suffix_worker' and model==m)>=1
            if (A/'prefix_plan.json').exists():
                assert coverage['plane_read',m,()]==1
                assert sum(c for (task,model,_),c in coverage.items() if task=='prefix_worker' and model==m)>=1
            if (A/'followup_plan.json').exists():
                for stage in ('write','read','opus'):
                    assert coverage['followup_run',m,(stage,)]==1
                assert coverage['followup_time',m,()]==1
            assert sum(c for (k,model,_),c in coverage.items() if k=='adaptive_worker' and model==m)>=2
            assert sum(c for (k,model,_),c in coverage.items() if k=='archive_worker' and model==m)>=6
        if (A/'response_plan.json').exists():
            assert coverage['response_run','qwen',()]==1
            assert coverage['response_run','dasheng',()]==int((A/'dasheng/trace/response/complete.json').exists())
        assert coverage['device_run','dasheng',()]==1
        assert coverage['background_run','qwen',('dev',)]==1
        if (A/'qwen/rank_example.json').exists():
            assert sum(c for (k,m,_),c in coverage.items() if k=='rank_worker' and m=='qwen')>=2
        if (A/'background_confirm.json').exists():assert coverage['background_run','qwen',('novel',)]==1
        for m in ('meralion','voxtral'):
            for stage in ('train','encode','decode'):assert coverage['family',m,(stage,)]==1
    stats=dict(completed=len(jobs),active=None if active is None else active['name'],
        maximum_concurrent=1 if rows else 0,cards=sorted({r['uuid'] for r in jobs}),
        elapsed_seconds=sum(r['seconds'] for r in jobs),
        failed=[r['token']+'-'+r['model'] for r in jobs if r['rc']!=0],
        different_source=[r['token']+'-'+r['model'] for r in jobs if not r['current_source']])
    print(json.dumps(stats))
    return dict(jobs=jobs,statistics=stats,resume=resumed_files(rows,complete),
                ancillary=checkpoint.verify(rows,complete))


def main():
    src=A/'events.jsonl'
    log=A/'run_events.jsonl'
    if '--seal' in sys.argv:
        assert src.is_file() and not log.exists()
        data=src.read_bytes()
        verify([json.loads(r) for r in data.splitlines()],True)
        assert data==src.read_bytes()
        with log.open('xb') as f:f.write(data)
    partial='--live' in sys.argv
    path=src if partial else log
    rows=[json.loads(r) for r in path.read_bytes().splitlines()]
    out=verify(rows,not partial)
    if not partial:save(A/'execution.json',dict(events=sha(path),**out))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()

"""Compact comparison sheet and single-device execution ledger, independent of the paper."""
import csv
import json
from datetime import datetime
from pathlib import Path
from pairing import D, MODELS, ARMS, SEEDS, ORIGINAL, sha, read, save

CONDITIONS = (*ARMS,'reference','full')
METRICS = (
    'F','R','S','strict','other_layout','nontied','signed_eight','signed_sixteen',
    'match','match_pair','redirect','redirect_pair','both_correct','rank','alignment',
    'P','H','interaction','adjusted','gain_joint','gain_inverse','axis_accuracy','ridge_center',
    'ridge_flip','edit_flip','canonical','present','absent','direct','present_rank','absent_rank',
    'forward_eight','reverse_eight','forward_sixteen','reverse_sixteen','neither',
    'coord_rank','fixed_noun_rank','gain_strict','edit_joint','sham_joint','edit_rank','sham_rank',
    'ridge_intact','ridge_edit','ridge_sham','center_minus_native','native_minus_ridge_flips',
    'present_read','absent_read','direct_read','present_accuracy','absent_accuracy','direct_accuracy',
    'present_presence','present_truth','absent_presence','absent_truth','present_written_S',
    'absent_written_S')
SPEECH = ('T','F','R','strict','match','speech','speech_pair','edit','sham','gain')
CONTRASTS = {
    'agree_minus_oppose':('S','alignment','P','adjusted','signed_eight'),
    'agree_minus_balanced':('S',),
    'balanced_minus_oppose':('S',),
    'balanced_minus_matched':('redirect_pair','match_pair','redirect','match','both_correct'),
    'full_minus_reference':('both_correct',),
}


def execution():
    for snapshot in D.glob('resume[0-9][0-9].json'):
        for path, expected in read(snapshot).items():
            assert sha(Path(path)) == expected, path
    inputs = {step:sha(D/f) for step,f in [('train','fit_design.json'),
                ('evaluate','score_design.json'),('domestic_eval','domestic_lock.json')]}
    active = None
    commands = []
    for row in (D/'events.jsonl').read_text().splitlines():
        e = json.loads(row)
        assert e['model'] in MODELS and e['design']==inputs[e['stage']]
        moment = datetime.fromisoformat(e['time'])
        token = tuple(e[k] for k in ('stage','model','gpu','uuid','pid','design'))
        if e['event']=='start':
            assert active is None and (not commands or moment >= datetime.fromisoformat(commands[-1]['stop_utc']))
            active = token
            start = moment
        else:
            assert e['event']=='exit' and active==token
            commands.append(dict(stage=e['stage'],model=e['model'],pid=e['pid'],gpu=e['gpu'],
                                 start_utc=start.isoformat(),stop_utc=moment.isoformat(),
                                 seconds=round((moment-start).total_seconds(),3),status=e['returncode']))
            active = None
    assert active is None
    successful = {(cmd['stage'],cmd['model']) for cmd in commands if cmd['status']==0}
    assert all((a,m) in successful for m in MODELS for a in ['evaluate','domestic_eval'])
    for m in MODELS:
        for stage,folder in [('train','fit'),('evaluate','test'),('domestic_eval','domestic')]:
            meta=read(D/m/folder/'complete.json')
            assert meta['design']==inputs[stage]
            record=[cmd for cmd in commands if cmd['model']==m and cmd['stage']==stage and cmd['status']==0]
            if record:
                x=record[-1]
                assert x['gpu']==meta['physical']
                x.update(device=meta['device'],peak_allocated_mib=meta['peak_mib'])
            else:
                assert stage=='train' # a replication may supply the archived fit
    save(D/'execution.json',dict(serialized=True,commands=commands,
         elapsed_gpu_process_hours=round(sum(c['seconds'] for c in commands)/3600,5)))
    print('One GPU worker at a time,',len(commands),'start/exit pairs')


def short_table():
    table=[]
    def append(model,corpus,timing,n,arm,metric,x):
        assert len(x)==5
        seeds=3 if arm in ('reference','full_minus_reference') else 0 if arm=='full' else 6
        table.append([model,corpus,timing,n,seeds,arm,metric,*[f'{v*100:.6f}' for v in x]])
    for m in MODELS:
        overall=read(D/m/'summary.json')
        control=read(D/m/'source_change.json')
        for tag,n in [('FSD',64),('ESC',16)]:
            for timing in ('seq','overlap'):
                a=overall['datasets'][tag][timing]['est']
                extra=control['datasets'][tag][timing]
                for name,metrics in [(v,METRICS) for v in CONDITIONS]+list(CONTRASTS.items()):
                    vals={**a[name],**extra.get(name,{})}
                    for key in metrics:
                        if key in vals:
                            append(m,tag,timing,n,name,key,vals[key])
                for arm,keys in [('full',('canonical','both_correct')),('reference',('gain_joint','S'))]:
                    if timing=='seq':
                        for key in keys:
                            append(m,tag,'seq_minus_overlap',n,arm,key,
                                overall['datasets'][tag]['seq_minus_overlap'][arm][key])
            pr=overall['datasets'][tag]['seq']
            if tag=='FSD':
                print(m,'FSD sequential',pr['gates'],'crossed',pr['cross_gates'])
        speech=read(D/m/'domestic_summary.json')
        for arm in (*CONDITIONS,'agree_minus_oppose','agree_minus_balanced','balanced_minus_oppose'):
            for key in SPEECH:
                if key in speech['est'][arm]:
                    append(m,'DESED','natural',32,arm,key,speech['est'][arm][key])
    assert len({tuple(r[:7]) for r in table})==len(table)
    file=D/'results.csv'
    with file.with_suffix('.part').open('w',newline='') as out:
        header=['model','corpus','timing','groups','seeds','condition','metric',
                'estimate','source_low','source_high','crossed_low','crossed_high']
        wr=csv.writer(out)
        wr.writerow(header)
        wr.writerows(table)
    file.with_suffix('.part').replace(file)
    print('All estimates and intervals scaled by 100,',len(table),'rows')


if __name__=='__main__':
    assert __debug__
    execution()
    short_table()

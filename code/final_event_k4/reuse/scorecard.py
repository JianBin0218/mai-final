"""A flat machine-readable index of paired estimates, group and crossed intervals."""
import json,os,csv,collections,sys
from pathlib import Path
import numpy as np
from worker import A,D
from design import read,sha,save,MODELS,locked


def estimates(record,prefix=()):
    if not isinstance(record,dict):return
    if all(k in record for k in ('mean','per_seed','groups','crossed')):
        yield prefix,record
        return
    for k,v in record.items():
        yield from estimates(v,(*prefix,k))


def sources(m):
    data=[('main','results','conditions'),('bounds','bounds','conditions'),('robustness','robustness','conditions')]
    for tag,f,key in data:yield tag,read(A/m/(f+'.json'))[key]
    yield 'calibration',read(A/m/'calibration_extra.json')['conditions']
    yield 'calibration_crowd',read(A/m/'calibration_extra.json')['crowd']
    yield 'word',read(A/m/'open_results.json')['subsets']
    cross=read(A/m/'reply_results.json')
    yield 'short_transfer',cross['conditions']
    yield 'word_agreement',read(A/'word_agreement.json')['models'][m]['samples']
    yield 'mixed_answers',{'reserved':cross['combined']}
    yield 'human',read(A/m/'crowd_results.json')['subsets']
    yield 'human_recheck',{'primary':read(A/m/'natural_results.json')}
    yield 'human_transfer',{'independent':read(A/m/'field_results.json')}
    yield 'rates',{'familiar_seq':read(A/m/'controls.json')}
    yield 'factor',read(A/m/'factor_results.json')['conditions']
    yield 'positions',{'familiar_seq':read(A/m/'position_results.json')}
    yield 'equal_bytes',{'familiar_seq':read(A/m/'compact_comparison.json')}
    yield 'equal_total',{'familiar_seq':read(A/m/'total_results.json')}
    if m=='qwen':
        evidence=read(A/m/'background_development.json')
        yield 'reference_dev',{k:evidence[k] for k in ('all64','pilot16')}
        if (A/'background_confirm.json').exists():
            yield 'reference',read(A/m/'background_results.json')['conditions']
    if m=='dasheng':
        yield 'same_device',{'familiar_seq':read(A/m/'device_results.json')}
    yield 'adaptive_dev',{'unseen_seq_first16':read(A/m/'adaptive_development.json')}
    if (A/'prefix_confirm.json').exists():
        yield 'suffix_development',read(A/m/'suffix_development.json')['conditions']
        yield 'suffix_test',read(A/m/'suffix_results.json')['conditions']
        yield 'continuation_accuracy',read(A/m/'correctness.json')['results']
        yield 'sessions',read(A/m/'sessions.json')['results']
        yield 'prefix_test',read(A/m/'prefix_results.json')['conditions']
    if (A/'prefix_plan.json').exists():
        yield 'prefix_dev',{'unseen_seq_first16':read(A/m/'prefix_development.json')}
    if (A/'followup_plan.json').exists():
        yield 'reserve',read(A/m/'followup_results.json')['conditions']
        yield 'recovery',read(A/m/'pair_recovery.json')['cohorts']
    yield 'overlap_fsd',read(A/m/'overlap.json')['fsd']
    yield 'overlap_human',read(A/m/'overlap.json')['crowd']


def rows():
    from itertools import chain
    paired=read(A/"binding_effects.json")["models"]
    for model in (*MODELS,'meralion','voxtral'):
        data=sources(model) if model in MODELS else [('transfer',read(A/model/'transfer.json')['conditions'])]
        for study,record in chain(data,[('binding_effects',paired[model]['results'])]):
            for path,item in estimates(record):
                group,*segments=path
                typ=segments.pop(0) if segments[0] in ('summary','contrasts') else 'audit'
                values=item['per_seed']
                assert np.isclose(item['mean'],np.mean(values),rtol=1.e-8,atol=1.e-8)
                assert len(values) in (1,3,6)
                assert np.isfinite([*item['groups'],*item['crossed'],item['mean'],*values]).all()
                assert item['groups'][0]<=item['groups'][1] and item['crossed'][0]<=item['crossed'][1]
                yield [model,study,group,typ,'/'.join(segments[:-1]),segments[-1],item['mean'],
                       *item['groups'],*item['crossed'],len(values),*values,*(['']*(6-len(values)))]


def main():
    tag=locked()
    target=A/'estimates.csv'
    columns=['model','study','condition','kind','method','measurement','estimate','group_low','group_high',
             'crossed_low','crossed_high','n_fits',*[f'value_{i}' for i in range(1,7)]]
    out=list(rows())
    assert len(out)==len(set(tuple(r[:6]) for r in out))
    with target.with_suffix('.part').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(columns)
        for row in out:
            assert len(row)==len(columns)
            w.writerow(row)
    target.with_suffix('.part').replace(target)
    records=collections.Counter(r[1] for r in out)
    assert locked()==tag
    save(A/'scorecard.json',dict(lock=tag,rows=len(out),by_study=records,sha=sha(target),
        units='percent for rates, percentage points for differences, 100 times S for signed scores',
        seeds='For n_fits=1 the single column is deterministic. Otherwise use the study-specific archived seed order.'))
    print('Wrote',len(out),'estimates',dict(records))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()

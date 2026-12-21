"""Independent post-failure test, reusing only the locked target logits."""
from collections import defaultdict
import json
import gzip
import os
import sys
import numpy as np
from background import N,ORDER,BYTES,ROOT,samples,folder,cutoff
from background_confirm import CHOICE,lock,choose
from background_score import block,summarize,KINDS
from bank_resample import intervals
from followup_design import STAGES,location,groups,stamp,PARTS,DRAWS,job
from design import save,sha,read,A


def read_trials():
    approved=stamp()
    scores=ROOT/'followup_results.json'
    primary=read(scores)
    assert primary['plan']==approved and primary['model']=='qwen'
    meta={}
    for stage in STAGES:
        path=location('qwen',stage)/'complete.json'
        assert primary['pins'][stage]==sha(path)
        meta[stage]=read(path)
        assert meta[stage]['job']==job('qwen',stage,approved)
    trials=defaultdict(list)
    stems=defaultdict(list)
    for key,c in groups():
        cohort=c[0]['tag']
        rows=[{} for _ in c]
        for stage in STAGES:
            p=location('qwen',stage)/f'{key}.json.gz'
            assert sha(p)==meta[stage]['files'][p.name]
            source=json.loads(gzip.decompress(p.read_bytes()))
            assert source['key']==key and source['job']==meta[stage]['job']
            for ref,row,values in zip(c,rows,source['clips'],strict=True):
                assert ref['wave']==values['wave'] and not set(row)&set(values['answers'])
                row.update(values['answers'])
        trials[cohort].append(block(rows))
        stems[cohort].append(c[0]['stems'])
    return trials,stems,primary,sha(scores)


def match(summary,reference):
    for k in ('matched','rewrite','frame','adaptive','opus'):
        if k not in summary:continue
        for f in ('match_pair','redirect_pair','match','redirect','both_correct'):
            assert summary[k][f]==reference[k][f],(k,f)


def classify(d):
    out={}
    for ci in KINDS:
        v=d['tests']['frame_rank'][ci]
        prior=d['tests']['frame'][ci]
        def lower(k):
            return d['contrasts'][k]['match_pair'][ci][0]
        rank=d['bank']
        def both(k):return rank[k][ci+'_bank'][0]
        out[ci]=dict(pass_original=v['original']['passed'],improves=lower('frame_rank-frame')>0.,
             repair=v['repair'],changes_failure=v['repair'] and not prior['original']['passed'],
             pass_with_rank_matched=v['rank_matched']['passed'],
             beats_oracle=d['global']['rank_minus_oracle'][ci][0]>0.,
             within_five_of_opus=lower('frame_rank-opus_rank')>=-5.,
             beats_opus=lower('frame_rank-opus_rank')>0.,
             repair_with_bank=both('old')>=-5. and both('new')>0. and both('single')>50. and both('frame')>0.)
    return out


def evaluate(blocks,stems,bank,primary,cfg,seed):
    result=summarize(blocks,stems,bank,cfg)
    match(result['summary'],primary['summary'])
    result['bank']=intervals(blocks,stems,bank,cfg,seed)
    result['checks']=classify(result)
    return result


def main():
    plan,h=lock()
    assert plan['bootstrap']==DRAWS
    if '--original' in sys.argv:assert choose()==read(CHOICE)
    cache='--cache' in sys.argv
    banks={k:samples(stage,cache) for k,stage in [('repeat','dev'),('novel','novel')]}
    data,names,ref,src=read_trials()
    rows={}
    cuts={}
    for k,n in PARTS.items():
        assert len(data[k])==n
        bank=banks[k]
        labels=set(t for q in names[k] for t in q)
        assert labels.issubset(bank[0]) and len(labels)=={'repeat':21,'novel':35}[k]
        assert all(set(v)==set(plan['methods'])|{'matched'} for v in data[k])
        rows[k]=evaluate(data[k],names[k],bank,ref['conditions'][k],DRAWS,plan['bank_seed'])
        cuts[k]={a:{q:cutoff(bank[1][a])[:,bank[0].index(q)].tolist()
                  for q in sorted(labels)} for a in plan['methods']}
        print(k,rows[k]['checks']['groups'])
        print({a:round(s['match_pair']['mean'],3) for a,s in rows[k]['summary'].items()})
        print('Bank sensitivity',rows[k]['bank'])
    assert lock()[1]==h
    save(ROOT/'background_results.json',dict(model='qwen',plan=h,source=src,reference_files=N,
        byte_cost=BYTES*N,order=ORDER,conditions=rows,cutoffs=cuts,
        manifests={k:sha(folder(k)/'complete.json') for k in ('dev','novel')}))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()

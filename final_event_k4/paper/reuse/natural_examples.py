"""Build the paired human follow-up from logged decisions. No audio or model needed."""
import numpy as np
from first import A
from design import read,sha
from nat_protocol import tag,location,PLAN
from nat_report import ALL,inputs
from measures import pred


def build(model,clips,original):
    result=read(A/model/'natural_results.json')
    assert result['plan']==tag() and result['model']==model
    assert result['policy']==read(PLAN)['policy'][model]
    assert result['reference']==sha(A/model/'crowd_results.json')
    assert len(original)==len(clips)==result['n']==198
    scores,repeat=inputs(model,result['plan'],False)
    assert result['replay']==repeat
    assert all(sha(location(model,s)/'complete.json')==d for s,d in result['manifests'].items())
    keys=[v for name in ALL for v in (name,'swap_'+name)]
    totals={name:0 for name in keys}
    fixed=displaced=opportunities=n=base=0
    for clip,out in zip(clips,original,strict=True):
        entry=scores[clip['key']]
        codes=out['records']={}
        for key in keys:
            # Each fit has one decision per current question and layout, for every write.
            y=pred(entry[key])
            assert y.shape==(6 if model=='qwen' else 1,4,4,2)
            assert (y==y[:,:1]).all()
            packed=(y[:,0].reshape(len(y),8)*(1<<np.arange(8))).sum(-1)
            codes[key]=packed.tolist()
            assert np.array_equal(y[:,0].reshape(len(y),8),((packed[:,None]>>np.arange(8))&1)>0)
        # Replay the browser's controls with a fresh write on each Matched diagonal.
        # This is different from the redirect benefit in the first table.
        for seed,mask in enumerate(out['yn']['matched']):
            assert len(out['yn']['matched'])==6
            for layout in (0,1):
                for pair in clip['pairs']:
                    for _,j,l in pair:
                        bit=lambda v,q:(v>>(2*q+layout))&1
                        matched=bool(bit(mask[j],j) and not bit(mask[l],l))
                        correct={}
                        for name,rows in codes.items():
                            v=rows[0 if len(rows)==1 else seed]
                            ok=correct[name]=bool(bit(v,j) and not bit(v,l))
                            totals[name]+=int(ok)
                        f,h=correct['frame'],correct['adaptive']
                        n+=1
                        base+=int(matched)
                        opportunities+=int(matched and not f)
                        fixed+=int(matched and not f and h)
                        displaced+=int(matched and f and not h)
    counts=dict(trials=n,opportunities=opportunities,restored=fixed,displaced=displaced)
    assert counts==result['restored']['counts']
    vals=result['summary']
    assert n==198*6*2*8 and np.isclose(100*base/n,vals['matched']['match_pair']['mean'])
    for name,value in totals.items():
        for field in ('redirect_pair','match_pair'):
            assert np.isclose(100*value/n,vals[name][field]['mean'])
    def interval(key,field):
        v=result['contrasts'][key][field]
        return [round(x,5) for x in [v['mean'],*v['groups']]]
    methods={k:dict(rate=round(100*totals[k]/n,5),swap=round(100*totals['swap_'+k]/n,5),
                    old=interval(k+'-matched','match_pair'),
                    passed=result['tests']['groups']['checks'][k]['passed']) for k in ALL}
    return dict(methods=methods,counts=counts,change=interval('adaptive-frame','redirect_pair'))

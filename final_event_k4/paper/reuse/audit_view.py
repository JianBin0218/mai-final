"""Replay the disclosure experiment using only the requested assignments."""
from first import A
from design import sha,read
from audit_choice import inspect_table,ask


def example(m,phase):
    plan=A/'audit_plan.json'
    decisions=read(A/('audit_'+phase+'.json'))
    assert decisions['plan']==sha(plan)
    info=decisions['models'][m]
    path=A/m/('audit_count_'+phase+'.json')
    assert info['input']==sha(path)
    method=read(plan)['focus'][m]
    field='length' if m=='dasheng' else 'storage'
    rows,total=inspect_table(read(path)[field],method)
    case=info['table'][field][method]
    out=dict(total=total,slots=len(rows),random=round(case['random']['mean'],2))
    for errors,kind in enumerate(('exact','robust')):
        out[kind]={'oracle':case[kind]['oracle']}
        for policy in ('guided','width'):
            truth={}
            trace=[]
            expected=case[kind][policy]
            for idx,bit in expected['history']:
                v=ask(rows,total,truth,errors,policy)
                assert v['next_slot']==idx and v['decision']=='unresolved'
                assert info['key'][idx]==bit and idx not in truth
                delta=rows[idx][0]
                trace.append([v['low'],v['high'],idx,bit,list(delta)])
                truth[idx]=bit
            final=ask(rows,total,truth,errors,policy)
            assert final['next_slot'] is None
            for k in ('low','high'):assert final[k]==expected[k]
            assert expected['status']==final['decision']
            trace.append([final['low'],final['high'],None])
            out[kind][policy]=trace
    return out

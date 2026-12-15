"""Aggregate lower-bound release, sufficient percentages and hidden-key witnesses."""
from first import A,MODELS,num
from prefix_tables import digest,read


def extend(t,nn,preview=None):
    combined=read((A if preview is None else preview)/'aggregate_check.json')
    where=A if preview is None else preview
    volume=read(where/'key_volume.json')
    assert volume['aggregate']==digest(where/'aggregate_check.json')
    assert volume['slots']==384 and volume['score']==combined['numerator']
    assert volume['threshold']==combined['proof']['needed_units']
    nn['pooled/volume']=num(volume['log2'],2)
    nn['pooled/keys']=f"{int(volume['compatible']):,}"
    nn['pooled/maximum']=f"{volume['maximum']:,}"
    nn['pooled/exact']=f"{int(volume['exact']):,}"
    proof=combined['proof']
    assert proof['status']=='conditional' and combined['answer'] and combined['one_flip_possible']
    nn['pooled/ask']=num(proof['sufficient_percent'],1)
    nn['pooled/actual']=num(combined['actual'],2)
    for k,v in proof['cells'].items():nn['pooled/'+k]=str(v['needed'])
    codes={'frame':'Frame','adaptive':'Full','half':'Half','selective':'Selective'}
    for i,m in enumerate(MODELS):
        if preview is None:
            result=t.get(m,'aggregate_bounds')
            assert result['source']==digest(A/m/'suffix_results.json')
            records=result['conditions']
        else:records=read(preview/(m+'-aggregate-results.json'))
        for j,(cohort,label) in enumerate((('repeat','Repeated'),('novel','New'))):
            v=records[cohort]
            assert v['file']==digest(A/m/('aggregate_'+cohort+'.json'))
            p=f'aggregate/{m}/{cohort}/'
            nn[p+'score']=num(v['score'],2)
            nn[p+'floor']=str(v['floor'])
            if i+j:t.line('certified')
            if i==1 and not j:t.line('coarse')
            for index,(name,text) in enumerate(codes.items()):
                record=v['tests'][name]
                g,x=record['groups'],record['crossed']
                for test in (g,x):
                    assert test['without_score']['status']=='unresolved'
                    assert test['disclosed']['forced_slots']==v['forced_slots']
                    assert test['disclosed']['status']=='unresolved' or (
                           (test['disclosed']['status']=='pass')==test['full_key']['passed'])
                def result_label(r):
                    move=r['disclosed']['status']
                    if move=='pass':return r'\textcolor{teal}{Pass}'
                    if move=='fail':return r'\textcolor{orange}{Fail}'
                    return 'Open'
                def first(r):
                    if r['disclosed']['status']=='unresolved':return '--'
                    return str(r['at_sufficient_floor']['old_floor'])
                def values(r):
                    z=r['disclosed']['lower']
                    return [num(z['new'],2,True),num(z['old'],2,True),num(z['single'],2)]
                t.row('certified',t.L[m] if not index and not j else '',label if not index else '',
                      str(v['floor']) if not index else '',text,*values(g),result_label(g),first(g),
                      *values(x),result_label(x),first(x))
                if name=='selective':
                    floor=g['sufficient_for_pass']
                    assert floor==x['sufficient_for_pass'] and v['floor']>=floor
                    assert all(r['at_sufficient_floor']['forced_slots']==0 for r in (g,x))
                    nn[p+'needed']=str(floor)
                    z=g['at_sufficient_floor']['lower']
                    a=x['at_sufficient_floor']['lower']
                    t.row('coarse',t.L[m] if not j else '',label,num(v['score'],2),floor,
                          *[num(z[tgt],2,tgt!='single') for tgt in ('new','old','single')],
                          *[num(a[tgt],2,tgt!='single') for tgt in ('new','old','single')])
            if m=='qwen' and cohort=='novel':
                pair=v['tests']['frame']['groups']['opposite_examples']
                assert pair[0]['original_units']==pair[1]['original_units'] and pair[0]['passed'] and not pair[1]['passed']
                nn['aggregate/equal']=num(pair[0]['old_percent'],3)
                for index,q in enumerate(pair):nn[f'aggregate/old{index}']=num(q['lower']['old'],2,True)

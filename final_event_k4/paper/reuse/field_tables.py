"""Materialize the fixed human transfer table independently of the reused cohort."""
from first import A,MODELS,num
from prefix_tables import digest,read


def extend(t,nn):
    info=read(A/'field_decision.json')
    assert info['plan']==digest(A/'field_plan.json') and info['inputs']==digest(A/'field.json')
    counts=read(A/'field.json')['counts']
    assert counts['used']==80
    for j,m in enumerate(MODELS):
        r=t.get(m,'field_results')
        assert r['plan']==info['plan'] and info['models'][m]==digest(A/m/'field_results.json')
        assert r['n']==80 and r['clusters']==40
        t.store(r,'field/'+m,nn)
        if j:
            for k in ('fieldhuman','fieldcost','fielddiff'):t.line(k)
        s=r['summary']
        decisions=r['decisions']
        basic=decisions['groups']
        for i,(key,label) in enumerate([('matched','Matched'),('text','Text'),('native','Raw Direct'),
                    ('frame','Frame'),('opus','Opus'),('adaptive','Adaptive'),('half','Half'),('selective','Selective')]):
            tested=key in basic['tests']
            diff=r['contrasts'].get(key+'-matched')
            swapped=s.get('swap_'+key)
            t.row('fieldhuman',t.L[m] if i==0 else '',label,t.mean(s[key],'match_pair'),
                  t.mean(s[key],'redirect_pair'),t.mean(s[key],'redirect'),
                  t.mean(swapped,'redirect_pair') if swapped else '--',
                  *[t.interval(diff[f],True) if tested else '--' for f in ('match_pair','redirect_pair')],
                  t.tick(basic['tests'][key]['passed']) if tested else '--')
        for i,key in enumerate(('matched','text','swap_selective','frame','opus','adaptive','half')):
            change=t.diff(r,'selective-'+key)
            label={'swap_selective':'Exchanged','matched':'Matched (new)'}.get(key,key.title())
            t.row('fielddiff',t.L[m] if not i else '',label,t.interval(change,True,d=2),
                  t.interval(change,True,'crossed',d=2))
        v=r['transfer']
        t.row('fieldcost',t.L[m],num(v['fetch']['mean'],2),t.interval(v['saved'],d=2),
             num(v['half_drift']['mean'],2),t.interval(v['drift'],d=2),
             num(v['random']['mean'],2),num(v['oracle']['mean'],2),
             t.interval(v['over_random'],d=2),t.tick(basic['efficiency']['passed']),
             t.tick(basic['passed']),t.tick(decisions['crossed']['passed']))
    for i,(file,label,policy) in enumerate([('natural_results','198 recheck','adaptive'),
                                             ('field_results','80 separate','selective')]):
        if i:t.line('humanoverview')
        for j,m in enumerate(MODELS):
            report=t.get(m,file)
            s=report['summary']
            diff=report['contrasts'][policy+'-matched']
            t.row('humanoverview',label if not j else '',t.L[m],t.mean(s['matched'],'match_pair'),
                  t.mean(s['matched'],'redirect_pair'),
                  *[t.mean(s[k],'redirect_pair') for k in ('frame','adaptive','opus',policy,'swap_'+policy)],
                  t.interval(diff['match_pair'],True),t.interval(diff['redirect_pair'],True))
    for mode in ('groups','crossed'):
        assert info[mode]==all(t.get(m,'field_results')['decisions'][mode]['passed'] for m in MODELS)


def accuracy(t,nn):
    for j,m in enumerate(MODELS):
        info=t.get(m,'correctness')
        assert info['protocol']==digest(A/'CORRECTNESS.md')
        assert info['sources']==dict(human=digest(A/m/'field_results.json'),
                                     controlled=digest(A/m/'suffix_results.json'))
        if j:t.line('benefit')
        for i,(k,label,n) in enumerate([('repeat','Repeated',128),('novel','New',64),('human','Human',80)]):
            cell=info['results'][k]
            assert cell['n']==n
            v=cell['estimates']
            t.store(v,'benefit/'+m+'/'+k,nn)
            net=v['pair_change_random']
            assert cell['advantage']==all(net[mode][0]>0 for mode in ('groups','crossed'))
            t.row('benefit',t.L[m] if not i else '',label,
                  *[num(v['pair_'+q]['mean'],2) for q in ('half','full','random','selective','oracle')],
                  t.interval(net,True,d=2),t.interval(net,True,'crossed',d=2),
                  num(v['fixed']['mean'],2),num(v['harmed']['mean'],2),t.tick(cell['advantage']))


def responses(t,nn):
    decision=read(A/'reply_decision.json')
    assert decision['plan']==digest(A/'reply_plan.json')
    for j,m in enumerate(MODELS):
        doc=t.get(m,'reply_results')
        assert doc['plan']==decision['plan'] and decision['models'][m]==digest(A/m/'reply_results.json')
        assert doc['combined']['source']==digest(A/m/'field_results.json')
        if j:
            for name in ('genmain','genextra','jointread'):t.line(name)
        data=doc['conditions']
        for k,v in data.items():t.store(v,'reply/'+m+'/'+k,nn)
        t.store(doc['combined'],'joint/'+m,nn)
        main=data['primary']
        assert (main['files'],main['questions'],main['clusters'])==(164,328,82)
        for i,arm in enumerate(('frame','adaptive')):
            f=main['tests'][arm]
            t.row('genmain',t.L[m] if i==0 else '',arm.title(),
                  t.mean(main['summary'][arm],'any',2),
                  *[t.interval(t.diff(main,arm+'-'+b,'any'),True) for b in
                      ('matched','text','swap_'+arm,'full','opus')],
                  t.tick(f['groups']['passed']),t.tick(f['crossed']['passed']))
        for k,label in (('primary','New 164'),('reserved','First 80'),('additional','Other 84'),('recheck','Retest 198')):
            v=data[k]
            t.row('genextra',t.L[m] if k=='primary' else '',label,
                  *[t.mean(v['summary'][a],'any') for a in
                    ('matched','text','full','opus','frame','adaptive','swap_adaptive')],
                  *[t.interval(t.diff(v,'adaptive-'+ref,'any'),True) for ref in ('frame','full')])
        joint=doc['combined']
        for i,k in enumerate(('matched','text','full','frame','adaptive','selective')):
            s=joint['summary'][k]
            swap=joint['summary'].get('swap_'+k)
            changes=joint['contrasts']
            t.row('jointread',t.L[m] if not i else '',k.title() if k!='full' else 'Raw Direct',
                  *[t.mean(s,a,2) for a in ('binary','word','joint')],
                  t.mean(swap,'joint',2) if swap else '--',
                  *[t.interval(changes[k+'-'+ref],True,d=2) if k+'-'+ref in changes else '--'
                        for ref in ('matched','text','swap_'+k,'frame')])
    for scheme in ('groups','crossed'):
        for code in ('adaptive','frame'):
            assert decision['tests'][code][scheme]==all(
                t.get(m,'reply_results')['conditions']['primary']['tests'][code][scheme]['passed']
                for m in MODELS)


def sessions(t,nn):
    for j,m in enumerate(MODELS):
        info=t.get(m,'sessions')
        inputs=info['inputs']
        assert info['model']==m and info['protocol']==digest(A/'SESSIONS.md')
        assert inputs['summary']==digest(A/m/'suffix_results.json')
        assert inputs['human']==digest(A/m/'field_results.json')
        assert all(inputs[key]==digest(A/m/key/'complete.json')
                   for key in ('short_prefix','reserve_read','reserve_write'))
        if j:
            t.line('sessions')
            t.line('cacheorder')
        for i,(k,label) in enumerate([('repeat','Repeated'),('novel','New'),('human','Human')]):
            v=info['results'][k]
            t.store(v,'session/'+m+'/'+k,nn)
            t.row('cacheorder',t.L[m] if i==0 else '',label,
                 num(v['order']['mean'],2),num(v['order_success']['mean'],2),
                 num(v['fixed']['mean'],2),num(4*v['extra']['mean']/100,2),
                 t.interval(v['fixed_vs_cached'],True,d=2))
            t.row('sessions',t.L[m] if i==0 else '',label,t.interval(v['saved'],d=2),
                num(4+v['repeat']['mean']/100,2),num(v['drift']['mean'],2),num(v['affected']['mean'],2),
                *[num(v[n]['mean'],2) for n in ('matched','half','full','cached')],
                t.interval(v['vs_full'],True,d=2),t.interval(v['vs_matched'],True,d=2))


def agreement(t,nn):
    v=read(A/'word_agreement.json')
    assert v['program']==digest(A/'word_agreement.py') and v['plan']==digest(A/'reply_plan.json')
    for j,m in enumerate(MODELS):
        data=v['models'][m]
        assert data['report']==digest(A/m/'reply_results.json')
        h=data['samples']['primary']
        assert h['n']==328 and h['clusters']==82
        pre='account/'+m+'/'
        t.store(h,pre.rstrip('/'),nn)
        if j:t.line('sameword')
        for i,k in enumerate(('frame','opus','adaptive')):
            r=h['summary'][k]
            for key,x in r.items():
                nn[pre+k+'/'+key]=str(x['count'])
            t.row('sameword',t.L[m] if not i else '',k.title(),*[r[z]['count'] for z in (
                'same_right','other_right','lost','same_wrong','other_wrong','fixed')],
                *[num(r[z]['mean'],2) for z in ('token_same','exact_full','any','literal')])
            assert r['full_correct']['count']==r['kept']['count']+r['lost']['count']
            assert r['any']['count']==r['kept']['count']+r['fixed']['count']
            for criterion in ('any','exact_full','literal'):
                ref=t.get(m,'reply_results')['conditions']['primary']['summary'][k][criterion]
                assert abs(r[criterion]['mean']-ref['mean'])<1e-9


def reference_keys(t, nn):
    doc = read(A/'reference_keys.json')
    for k, fn in [('design','REFERENCE_KEYS.md'),('program','reference_keys.py'),('plan','reply_plan.json')]:
        assert doc[k] == digest(A/fn)
    comparisons = ('matched','text','swap_adaptive','full','frame','opus')
    counts = doc['models']['qwen']['distinct_counts']
    nn['ref/ties'] = str(counts['3'])
    nn['ref/unanimous'] = str(counts['1'])
    for j,m in enumerate(MODELS):
        r = doc['models'][m]
        assert counts == r['distinct_counts'] and r['report'] == digest(A/m/'reply_results.json')
        v = r['contrasts']
        prefix = 'ref/'+m+'/'
        nn[prefix+'variable'] = str(v['full']['majority']['variable'])
        nn[prefix+'low'] = num(v['full']['majority']['minimum']['groups'][0],2)
        nn[prefix+'cross'] = num(v['matched']['majority']['minimum']['crossed_bound'][0],2)
        if j:t.line('oneanswer')
        for key,title in [('any','Any'),('votes','Vote'),('majority','Majority'),('submitted','Any single')]:
            cells = []
            for k in comparisons:
                s = v[k][key]
                if 'minimum' in s:s = s['minimum']
                cells.append(num(s['mean'],2,sign=True)+r'\,{\scriptsize ('+num(s['groups'][0],2)+')}')
            t.row('oneanswer',t.L[m] if key=='any' else '',title,*cells)

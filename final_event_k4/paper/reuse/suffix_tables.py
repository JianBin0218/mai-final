"""Matched suffix requests and disagreement with the full file."""
from first import A,MODELS,num
from prefix_tables import digest,read


def headlines(t,nn):
    plan=read(A/'suffix_plan.json')
    for m in MODELS:
        info=plan['models'][m]
        assert info['source']==digest(A/m/'prefix_dev/complete.json')
        base='suffix/'+m+'/'
        nn[base+'threshold']=num(info['threshold'],3)
        nn[base+'n']=f"{info['n']:,}"
        nn[base+'requests']=f"{info['requests']:,}"
        pilot=t.get(m,'suffix_development')
        assert pilot['plan']==digest(A/'suffix_plan.json')
        transfer=pilot['conditions']['development']['transfer']
        nn[base+'pilot']=num(transfer['drift']['mean'],2)


def table(t,m,key,r,label,nn):
    base='suffix/'+m+'/'+key
    t.store(r,base,nn)
    test=r['checks']['groups']
    assert test['passed']==(test['efficient'] and test['task'])
    v=r['transfer']
    task=r['task']
    def show(k):return t.interval(v[k],d=2)
    def point(k):return num(v[k]['mean'],2)
    def change(k,f='match_pair'):
        return t.interval(t.diff(task,'selective-'+k,f),True,d=2)
    a,b=(t.L[m] if key=='repeat' else ''),label
    t.row('suffix',a,b,point('fetch'),show('saved'),point('half_drift'),show('drift'),
          point('random'),point('oracle'),show('over_random'),t.tick(test['efficient']))
    t.row('suffixqa',a,b,num(t.condition(task,'selective','match_pair')['mean'],2),
          change('matched'),change('matched','redirect_pair'),
          t.interval(t.condition(task,'selective','redirect'),d=2),
          t.tick(test['task']),t.tick(r['checks']['crossed']['passed']))
    t.row('suffixbound',a,b,change('planes'),change('adaptive'),show('exposed'),
          num(2*v['drift']['mean'],2))


def extend(t,nn):
    headlines(t,nn)
    meta=read(A/'suffix_checks.json')
    assert meta['plan']==digest(A/'suffix_plan.json')
    for j,m in enumerate(MODELS):
        r=t.get(m,'suffix_results')
        assert meta['files'][m]==digest(A/m/'suffix_results.json')
        assert r['source']==digest(A/m/'prefix_results.json') and r['plan']==meta['plan']
        if j:
            for k in ('suffix','suffixqa','suffixbound'):t.line(k)
        if j:t.line('overview')
        fresh=t.get(m,'followup_results')
        for key,name in [('repeat','Prior'),('novel','New')]:
            follow=fresh['conditions'][key]
            sel=r['conditions'][key]
            assert follow['policy']=='adaptive'
            for arm in ('adaptive','matched'):
                for f in ('match_pair','redirect_pair'):
                    assert t.condition(follow,arm,f)['mean']==t.condition(sel['task'],arm,f)['mean']
            t.row('overview',t.L[m] if key=='repeat' else '',
                  'Repeated (128)' if key=='repeat' else 'New (64)',
                  t.mean(t.condition(follow,'matched','match_pair')),t.mean(t.condition(follow,'matched')),
                  *[t.mean(t.condition(follow,k)) for k in ('frame','uniform','adaptive','opus')],
                  t.mean(t.condition(sel['task'],'selective')),
                  num(sel['transfer']['saved']['mean'],2),num(sel['transfer']['drift']['mean'],2))
            table(t,m,key,r['conditions'][key],name,nn)

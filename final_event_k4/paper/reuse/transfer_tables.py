"""Tables for diagnosis and the separately locked response to held-out names."""
from first import A,MODELS,num,lr
import hashlib
import numpy as np

LABEL=dict(matched='Matched',frame='Frame',adaptive='Variable bits',uniform='Constant bits',
           initial='Initial, variable',rewrite='Full Rebind',opus='Opus')
COHORTS={'repeat':'Repeated names','novel':'New names'}


def ordering(t,nn):
    d=t.get('qwen','ordering')
    assert d['primary']==hashlib.sha256((A/'qwen/results.json').read_bytes()).hexdigest()
    for k,name in [('rewrite','Full Rebind'),('bf_rebind','BF16 Rebind'),('q8_rebind','8-bit Rebind'),
         ('rebind','Frame Rebind'),('full','Full Direct'),('direct','Frame Direct')]:
        v=d['summary'][k]
        c=v['ceilings']
        t.row('ordering',name,num(v['paired']),num(c['global']['paired']),num(c['question']['paired']),
              num(v['ordered']),num(v['miss']),num(v['false_alarm']))
    row=d['summary']['rebind']
    for k in ('paired','ordered','miss','false_alarm'):
        nn['diagnostic/'+k]=num(row[k])
    for k in ('global','question'):
        nn['diagnostic/'+k]=num(row['ceilings'][k]['paired'])
    s=row['against_rewrite']
    for k in ('lost','lost_and_still_ordered','declining','gained'):
        nn['diagnostic/'+k]=str(s[k])
    assert len(s['named'])==32
    p=row['calibration']
    nn['diagnostic/q75']=num(p['known_negatives']['75']['paired'])
    nn['diagnostic/mixed']=num(p['balanced_median']['paired'])
    nn['diagnostic/total']=f"{row['n']:,}"


def development(t,nn):
    info=t.get('qwen','background_development')
    for k,text in [('all64','Earlier 64'),('pilot16','First 16')]:
        r=info[k]
        prefix='background/'+k
        t.store(r,prefix,nn)
        if k=='pilot16':t.line('backdev')
        for j,name in enumerate(['matched','frame','rewrite']+(['adaptive','opus'] if k=='pilot16' else [])):
            s=r['summary']
            t.row('backdev',text if j==0 else '',LABEL[name],
                  *[t.mean(s[arm],q) for arm in (name,name+'_rank') for q in ('match_pair','miss','false_alarm')],
                  t.interval(t.diff(r,name+'_rank-'+name,'match_pair'),True))
    assert info['advance']==(t.condition(info['all64'],'frame_rank')['mean']>t.condition(info['all64'],'frame')['mean'] and
        t.condition(info['all64'],'frame_rank')['mean']>=t.condition(info['all64'],'matched','match_pair')['mean']-5.)


def additional(t,nn):
    results=t.obj(A/'followup_checks.json')
    for m in MODELS:
        obj=t.get(m,'followup_results')
        assert obj['plan']==results['plan']
        for key in COHORTS:
            r=obj['conditions'][key]
            assert r['n']=={'repeat':128,'novel':64}[key]
            prefix='follow/'+m+'/'+key
            t.store(r,prefix,nn)
            if m=='dasheng':t.line('follow'+key)
            for j,k in enumerate(['matched','rewrite','frame','uniform','initial','adaptive','opus']):
                if k not in r['summary']:continue
                label=LABEL[k]
                if k==r['policy']:label=r'\textbf{'+label+'}'
                z=r['summary'][k]
                flag=t.tick(r['tests'][k]['groups']['passed']) if k in r['tests'] else '--'
                comp=r['contrasts'].get(k+'-matched')
                t.row('follow'+key,t.L[m] if j==0 else '',label,t.mean(z,'match_pair'),t.mean(z,'redirect_pair'),
                 *[t.interval(comp[f],True) if comp else '--' for f in ('match_pair','redirect_pair')],
                 t.interval(z['redirect']),flag)
            code=r['policy']
            comparisons=['opus'] if code=='frame' else ['frame','uniform','opus']
            for j,k in enumerate(comparisons):
                d=t.diff(r,code+'-'+k)
                t.row('comparefollow',t.L[m] if not j and key=='repeat' else '',COHORTS[key] if not j else '',
                      LABEL[code] if not j else '',LABEL[k],t.interval(d,True),t.interval(d,True,'crossed'),
                      num(r['macro'][code]['redirect_pair']-r['macro'][k]['redirect_pair'],sign=True))
            if 'adaptive' in r['summary'] and m=='qwen':
                a=r['contrasts']['adaptive-initial']
                assert abs(a['match_pair']['mean'])<1.e-9
        t.line('comparefollow') if m=='qwen' else None
        chk=t.obj(A/'digest_cost.json')
        assert chk['log']==hashlib.sha256((A/'digest_readings.json').read_bytes()).hexdigest() and chk['files']==128
        nn['follow/'+m+'/hash']=num(chk['paired'][m]['median'],2,True)
        tm=results['timing'][m]
        assert tm['n']==128
        nn['follow/'+m+'/init']=num(tm['init_ms'])
        nn['follow/'+m+'/ram']=num(tm['derived_bytes']/1024**2,3)
        if m=='dasheng':t.line('followtime')
        # JSON sorts "16" before "4". Use the header order and verify it on individual times.
        counts=('1','4','16')
        assert set(tm['projected'])==set(counts)
        moves=[('write',tm['write']),('read',tm['read'])]+[(n,tm['projected'][n]) for n in counts]
        times=t.get(m,'followup_time')['rows']
        assert len(times)==tm['n']
        for j,k in enumerate(dict.fromkeys(['frame',obj['config']['method'],'opus'])):
            expected=[np.median([r['write'][k]+n*r['read'][k] for r in times]) for n in (1,4,16)]
            assert np.allclose(expected,[v[k]['median'] for _,v in moves[2:]],atol=1e-8,rtol=0)
            raw=[num(y[k]['median']) for _,y in moves]
            if k!='opus':
                # Only the deployed feature rule is timed as a paired contrast.
                g=k+'-opus'
                raw+=[num(v[g]['median'],sign=True) if g in v else '--' for _,v in moves[:2]]
            else:raw.extend(['--','--'])
            t.row('followtime',t.L[m] if not j else '',LABEL[k],*raw)
            for moment,v in moves:
                nn['follow/'+m+'/ms/'+k+'/'+moment]=num(v[k]['median'])
                if k=='adaptive':
                    nn['follow/'+m+'/ms/diff/'+moment]=num(v['adaptive-opus']['median'],sign=True)


def ranks(t,nn):
    z=t.get('qwen','background_results')
    assert z['byte_cost']==1015808
    for key,text in COHORTS.items():
        r=z['conditions'][key]
        t.store(r,'rank/'+key,nn)
        if key=='novel':
            for table in ('rank','bank','directcut'):t.line(table)
        for j,k in enumerate(['matched','frame','adaptive','opus','rewrite']):
            w=k+'_rank'
            if k not in r['summary']:continue
            d=r['summary'][w]
            q=r['tests'][w]['groups'] if k!='matched' else None
            old=r['summary'][k]
            t.row('rank',text if not j else '',LABEL[k],t.mean(old,'match_pair'),t.mean(d,'match_pair'),
                 t.mean(d,'miss'),t.mean(d,'false_alarm'),t.interval(t.diff(r,w+'-'+k,'match_pair'),True),
                 t.interval(t.diff(r,w+'-matched'),True),
                 t.tick(q['original']['passed']) if q else '--',t.tick(q['rank_matched']['passed']) if q else '--')
        raw=r['summary']
        oracle=r['global']
        delta=r['contrasts']['frame_rank-frame']['match_pair']
        t.row('directcut',text,t.mean(raw['frame'],'match_pair'),
              *[t.mean(raw['frame_rank'+k],'match_pair') for k in ('3','7','15','')],
              t.mean(oracle,'oracle'),t.interval(oracle['rank_minus_oracle'],True),t.interval(delta,True))
        rates={'new':t.diff(r,'frame_rank-matched'),'old':t.diff(r,'frame_rank-matched','match_pair'),
               'single':t.condition(r,'frame_rank','redirect'),'frame':delta}
        for j,k in enumerate(('new','old','single','frame')):
            v=r['bank'][k]
            label={'old':r'$\Delta M$','new':r'$\Delta P$','frame':'Gain over Frame','single':'Single'}[k]
            nn['bank/'+key+'/'+k+'/XS']=lr(v['crossed_bank'])
            t.row('bank',text if not j else '',label,num(rates[k]['mean'],sign=k!='single'),
                 lr(rates[k]['groups']),lr(rates[k]['crossed']),lr(v['groups_bank']),lr(v['crossed_bank']))


def extend(t,nn):
    ordering(t,nn)
    development(t,nn)
    cost(t,nn)
    if (A/'followup_plan.json').is_file():
        additional(t,nn)
        recovery(t,nn)
    if (A/'background_confirm.json').is_file():ranks(t,nn)


def cost(t,nn):
    """Exact expectations over sub-banks and random read orders."""
    study=t.obj(A/'paired_read.json')
    assert all(hashlib.sha256((A/file).read_bytes()).hexdigest()==h for file,h in study['code'].items())
    assert not study['expand']
    for m,r in study['models'].items():
        assert r['source']==hashlib.sha256((A/m/'anchored/complete.json').read_bytes()).hexdigest()
        for name,method in r['rules'].items():
            assert len(method['groups'])==12
            assert method['paired']==100*sum(f['pair'] for f in method['groups'])/192
            nn[m+'/penalty/'+name]=num(method['paired'])
    slots=t.obj(A/'rank_slots.json')
    assert slots['source']==hashlib.sha256((A/'anchor_results.json').read_bytes()).hexdigest()
    for m in MODELS:
        r=slots['models'][m]
        assert r['source']==hashlib.sha256((A/m/'anchored/complete.json').read_bytes()).hexdigest()
        for label,q in r['results'].items():
            assert q['groups']==12
            nn[m+'/rank_slots/'+label]=num(q['paired'])
    extra=(A/'background_confirm.json').is_file()
    earlier=t.get('qwen','rank_cost')
    record=t.get('qwen','rank_cost_test') if extra else earlier
    assert earlier['cohorts']['earlier']==record['cohorts']['earlier']
    for key,path in [('development','background_development')]+([('test','background_results')] if extra else []):
        assert record['sources'][key]==hashlib.sha256((A/'qwen'/(path+'.json')).read_bytes()).hexdigest()
    cohorts={'earlier':'Earlier 64',**(COHORTS if extra else {})}
    for cohort,label in cohorts.items():
        v=record['cohorts'][cohort]
        b=v['subsets']
        d=v['cost']
        assert 8<=d['mean_order']<=31 and b['31']['expected']==v['paired']
        assert 8<=d['minimum']<=d['stored_order']<=d['largest']<=31
        t.row('subsets',label,*[num(b[str(n)]['expected']) for n in (3,7,15,31)],
              num(d['mean_order']),num(d['stored_order']),num(d['percent_saved']))
        for name in ('mean_order','percent_saved'):
            nn['cost/'+cohort+'/'+name]=num(d[name])


def recovery(t,nn):
    labels={**LABEL,'frame_rank':'Frame + reference'}
    for m in MODELS:
        res=t.get(m,'pair_recovery')
        assert res['sources']['scores']==hashlib.sha256((A/m/'followup_results.json').read_bytes()).hexdigest()
        for key,title in COHORTS.items():
            z=res['cohorts'][key]
            n=z['trials']
            if key!='repeat' or m!='qwen':t.line('recovery')
            methods=z['methods']
            order=[k for k in ('uniform','adaptive','opus','frame_rank') if k in methods]
            for j,method in enumerate(order):
                v=methods[method]
                c=v['counts']
                e=v['effects']
                assert 0<=c['restored_unordered']<=c['restored']<=c['opportunities']<=n
                nn.update({'recover/'+m+'/'+key+'/'+method+'/'+k:f'{x:,}' for k,x in c.items()})
                t.row('recovery',t.L[m] if not j else '',title if not j else '',labels[method],
                      *[f'{c[k]:,}' for k in ('opportunities','restored','restored_unordered','displaced')],
                      t.interval(e['old_effect'],True),t.interval(e['other_effect'],True),
                      num(e['net']['mean'],sign=True))


def paths(t,nn):
    # All four models use Rebind here, including MiDashengLM.
    sha=lambda p:hashlib.sha256((A/p).read_bytes()).hexdigest()
    doc=t.obj(A/'binding_effects.json')
    assert doc['method']==sha('binding_effects.py') and doc['analysis']==sha('BINDING_EFFECTS.md')
    assert doc['lock']==sha('lock.json') and doc['sources']==sha('rendered.json')
    for j,m in enumerate((*MODELS,'meralion','voxtral')):
        v=doc['models'][m]
        assert v['fits']==(6 if m in MODELS else 3)
        assert all(h==sha(A/m/p) for p,h in v['sources'].items())
        if j:t.line('paths')
        for i,key in enumerate(('familiar','unseen')):
            u=v['results'][key]
            t.store(u,'effects/'+m+'/'+key,nn)
            val=lambda k:num(u[k]['mean'],2,True)
            t.row('paths',t.L[m] if not i else '',('Known','Withheld')[i],
                  val('raw_bound'),val('timing_raw'),val('coding_current'),
                  val('coding_first'),t.interval(u['timing_code'],True,d=2),
                  t.interval(u['timing_code'],True,'crossed',d=2),
                  t.interval(u['interaction'],True,d=2),val('net'))


def name_mix(t,nn):
    from fractions import Fraction
    study=t.obj(A/'name_shift.json')
    sha=lambda path:hashlib.sha256((A/path).read_bytes()).hexdigest()
    assert study['program']==sha('name_shift.py') and study['unit']==48
    for i,m in enumerate(MODELS):
        data=study['models'][m]
        assert data['report']==sha(m+'/followup_results.json')
        if i:t.line('mix')
        for pool,kind in [('repeat','Repeated'),('novel','New')]:
            base='mix/'+m+'/'+pool+'/'
            block=data['cohorts'][pool]
            n=len(block['counts'])
            task=block['methods']['adaptive']
            tests=task['tests']
            stats=[]
            for key in ('retention','gain','single'):
                metric=tests[key]
                nn[base+key+'/min']=num(metric['minimum'],2,sign=key!='single')
                nn[base+key+'/count']=str(block['counts'][metric['worst']]['n'])
                stats.extend([num(metric['macro'],2,sign=key!='single'),nn[base+key+'/min'],
                              str(metric['qualifying'])+'/'+str(n)])
            r=task['infimum']
            nn[base+'radius']=num(100*float(Fraction(r)),2) if r else 'All'
            t.row('mix',t.L[m],kind,*stats,nn[base+'radius'])

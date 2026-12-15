"""Generate numeric statements and table cells from the archived reports."""
import collections,json,sys,os,hashlib
import numpy as np
from first import MODELS,LABELS,S,K,A,D,num,lr,macros,old

READS=('rebind','direct')
CAP='familiar_seq'
COHORTS={CAP:'Known, sequential','familiar_overlap':'Known, overlap',
          'unseen_seq':'Withheld, sequential','unseen_overlap':'Withheld, overlap','home_raw':'DESED triads'}
L={'qwen':'Qwen','dasheng':'MiDashengLM','meralion':'MERaLiON','voxtral':'Voxtral'}
ARMS={'matched':'Matched','q4_early':'Early 4-bit','rebind':'Rebind','direct':'Direct','full':'Full Direct',
      'pool4':'Four means','balanced':'Balanced','blind':'Blind','rewrite':'Full Rebind',
      'bf_rebind':'BF16 Rebind','bf_direct':'BF16 Direct','q8_rebind':'8-bit Rebind','q8_direct':'8-bit Direct',
      'legacy_acoustic':'Old acoustic','original':'Prior Matched','split':'Prior split'}
DATA={}
ROWS=collections.defaultdict(list)
STAMP=hashlib.sha256((A/'lock.json').read_bytes()).hexdigest()


def obj(path):
    if path not in DATA:DATA[path]=json.loads(path.read_text())
    return DATA[path]


def get(m,part):
    v=obj(A/m/(part+'.json'))
    if 'model' in v:assert v['model']==m
    if 'lock' in v:assert v['lock']==STAMP
    return v


def percent(v,k=1):
    return num(v,k)+r'\%'


def mean(v,key=None,decimals=1):
    return num((v if key is None else v[key])['mean'],decimals)


def interval(v,plus=False,mode='groups',d=1):
    x=v[mode]
    return num(v['mean'],d,sign=plus)+r'\,{\scriptsize ['+num(x[0],d)+', '+num(x[1],d)+']}'


def condition(v,name,field='redirect_pair'):
    return v['summary'][name][field]


def diff(v,key,field='redirect_pair'):
    return v['contrasts'][key][field]


def row(table,*args):
    ROWS[table].append(' & '.join(str(a) for a in args)+r' \\')


def line(table,item=r'\midrule'):
    ROWS[table].append(item)


def tick(status):
    return r'\textcolor{teal}{Yes}' if status else r'\textcolor{orange}{No}'


def store(v,prefix,out):
    # Make every numerical reference in the narrative resolvable to a report path.
    if not isinstance(v,dict):return
    if 'mean' in v and 'groups' in v and 'crossed' in v:
        s=v['mean']
        out[prefix]=num(s)
        out[prefix+'/signed']=num(s,sign=True)
        out[prefix+'/CI']=lr(v['groups'])
        out[prefix+'/X']=lr(v['crossed'])
        out[prefix+'/two']=num(s,2)
        if 'per_seed' in v:out[prefix+'/seedrange']=num(min(v['per_seed']))+'--'+num(max(v['per_seed']))
        return
    for k,t in v.items():store(t,prefix+'/'+k,out)


def study(m,n,nn):
    baseline=get(m,'results')
    bounds=get(m,'bounds')['conditions']
    check=get(m,'robustness')['conditions']
    policy=baseline['policy']
    assert policy==obj(A/'lock.json')['choices'][m]['method']
    first=baseline['conditions'][CAP]
    if n:
        for t in ('method','sensitivity','limits','timing','legacy','crossed','calibrated','spend','subset','unanimity','readcost','overlap'):
            line(t)
    for key,r in baseline['conditions'].items():
        store(r,m+'/'+key,nn)
        if key in check:
            store(check[key],m+'/robust/'+key,nn)
            store(bounds[key],m+'/bounds/'+key,nn)
        for option in ('policy','direct','rebind'):
            test=r['tests'][option]
            method=policy if option=='policy' else option
            for mode in ('groups','crossed'):
                assert (diff(r,method+'-matched')[mode][0]>0 and
                        diff(r,method+'-matched','match_pair')[mode][0]>=-5 and
                        condition(r,method,'redirect')[mode][0]>50)==test[mode]['passed']
    # The primary table has simultaneous visibility of transfer and possible harm.
    for group,label in COHORTS.items():
        r=baseline['conditions'][group]
        prior=r['summary']['matched']
        target=r['summary'][policy]
        chosen=r['contrasts'][policy+'-matched']
        flag=r['tests']['policy']['groups']['passed']
        assert np.isclose(target['match_pair']['mean'],target['redirect_pair']['mean'])
        row('primary_'+group,L[m],mean(prior,'match_pair'),mean(prior,'redirect_pair'),
             mean(target,'redirect_pair'),interval(chosen['match_pair'],True),interval(chosen['redirect_pair'],True),
             interval(target['redirect']),tick(flag))
        full_label=label if group!='home_raw' else 'DESED'
        row('crossed',L[m] if group==CAP else '',full_label,interval(chosen['match_pair'],True,'crossed'),
             interval(chosen['redirect_pair'],True,'crossed'),interval(target['redirect'],False,'crossed'),
             tick(r['tests']['policy']['crossed']['passed']))
        row('universal_'+group,L[m],*[item for kind in READS for item in (
                mean(condition(r,kind)),interval(diff(r,kind+'-matched','match_pair'),True),
                interval(diff(r,kind+'-matched'),True),tick(r['tests'][kind]['groups']['passed']))])
        if group!='home_raw':
            extra=check[group]
            count=extra['delta_new_direction']
            delta=extra['drop_event']['delta_new']
            r1=extra['overall']
            row('sensitivity',L[m] if group==CAP else '',full_label,len(extra['by_event']),
              num(extra['macro']['delta_old'],sign=True),num(extra['macro']['delta_new'],sign=True),
              str(count['events_up'])+'/'+str(len(delta)),num(min(delta.values()))+' to '+num(max(delta.values())),
              interval(r1['delta_new_strict'],True))
            joint=extra['all_four']
            row('unanimity',L[m] if group==CAP else '',full_label,mean(joint,'baseline'),
                mean(joint,'current'),interval(joint['delta'],True),mean(joint,'baseline_strict'),
                mean(joint,'current_strict'),interval(joint['delta_strict'],True))
            if group==CAP:
                for k,z in extra['overall'].items():nn[f'{m}/weighted/{k}']=mean(z)
                for k,z in extra['macro'].items():nn[f'{m}/macro/{k}']=num(z,sign=k.startswith('delta'))
                for k,z in count.items():nn[f'{m}/up/{k}']=str(z)
    s=first['summary']
    for arm in ('matched','balanced','blind','pool4','q4_early','rebind','direct','bf_rebind','bf_direct',
                'q8_rebind','q8_direct','rewrite','full'):
        v=s[arm]
        values=[mean(v,k) for k in ('match_pair','redirect_pair','redirect','both_correct','tied','yes','agree_rewrite')]
        label=ARMS[arm]
        if arm==policy:label=r'\textbf{'+label+'}'
        row('method',L[m] if arm=='matched' else '',label,*values)
    for k in ('original','split'):
        v=s[k]
        row('legacy',L[m] if k=='original' else '',ARMS[k],
             *[mean(v,t) for t in ('match','match_pair','redirect','redirect_pair','both_correct')])
    for j,arm in enumerate(('matched','q4_early','rebind','direct')):
        b=bounds[CAP][arm]
        row('limits',L[m] if j==0 else '',ARMS[arm],num(b['S']['mean'],sign=True),
            num(b['signed_bound']),mean(b,'ceiling'),mean(b,'row_ceiling'),
            *[mean(b,k) for k in ('redirect_pair','both_follow','both_reverse','reversed_pair')])
    for j,name in enumerate(('rebind-q4_early','rebind-direct','rebind-rewrite','direct-full')):
        x,y=name.split('-')
        row('timing',L[m] if j==0 else '',ARMS[x],ARMS[y],
            interval(diff(first,name),True),interval(diff(first,name,'both_correct'),True))
    for what,values in baseline['spotcheck'].items():
        nn[m+'/spot/'+what]=str(values['mismatch'])+'/'+str(values['total'])
    for seedid,seed in enumerate((17,23,41,53,67,79)):
        for k in ('match_pair','redirect_pair'):
            z=first['contrasts'][policy+'-matched'][k]['per_seed']
            nn[f'{m}/{seed}/{k}']=num(z[seedid],sign=True)


def selection(m,n,nn):
    fixed=obj(A/'budget_lock.json')[m]
    validation=get(m,'retention')
    assert fixed['choices']==validation['choices']
    target=fixed['choices']['worst']
    nn[f'{m}/rule']='Abstain' if target is None else target.split('_')[0].title()
    orientation=obj(A/'orientation.json')['models'][m]
    assert orientation['dev']['true_favored']==orientation['dev']['slots']==64
    for k,v in orientation['test'].items():
        if isinstance(v,int):nn[m+'/orientation/'+k]=str(v)
    for key in fixed['table']:
        v=fixed['table'][key]
        z=validation['table'][key]
        k,d=key.split('_')
        a=num(z['bytes']/1024).removesuffix('.0')
        name=k.title()
        if key==target:
            nn[m+'/chosen/U']=num(v['U'],2)
            nn[m+'/chosen/bytes']=a
            nn[m+'/chosen/reduction']=str(d)
            nn[m+'/chosen/P']=num(z['paired'])
            nn[m+'/chosen/M']=num(-z['loss'],sign=True)
            nn[m+'/chosen/U_test']=num(z['U'],2)
            nn[m+'/chosen/bound']=num(z['gain_bound'])
            store(z,m+'/chosen',nn)
            name=r'\textbf{'+name+'}'
        suffix='_'.join([m,d])
        row('choice_'+suffix, name, num(v['U'],2),num(v['d'],2),num(v['loss'],2,True),
            num(z['U'],2),num(z['paired']),interval(z['delta_old'],True),
            interval(z['delta_new'],True),tick(z['passes']['groups']))
        nn[f'{m}/cap/{d}']=a
    for k,v in fixed['choices'].items():
        val=r'\emph{None}' if v is None else v.split('_')[0].title()+' '+num(validation['table'][v]['bytes']/1024).removesuffix('.0')
        nn[m+'/select/'+k]=val


def comparisons(m,n,nn):
    control=get(m,'controls')
    stat=get(m,'latency_summary')
    focus=control['policy']
    costs=stat['stage_ms']
    full=get(m,'results')['conditions'][CAP]
    cal=get(m,'calibration_extra')
    sev=cal['conditions'][CAP]
    for key,t in (('rate',control),('cal',sev)):store(t,m+'/'+key,nn)
    for kind in ('raw','opus','q4','div2','div4','div8','pool4'):
        width=control['sizes'].get(kind)
        desc={'raw':'Uncompressed','opus':'Opus','pool4':'Four means','q4':'4-bit frames'}.get(kind,'4-bit frames')
        amount=(r'--' if kind=='raw' else (num(width['mean']/1024,2) if kind=='opus' else num(width/1024).removesuffix('.0')))
        row('spend',L[m] if kind=='raw' else '',desc,amount,
            *[interval(condition(control,kind+'_'+k)) for k in ('rebind','direct')])
    for j,k in enumerate(('matched','q4_early','direct','rebind','full','pool4','legacy_acoustic','bf_direct','opus')):
        if k=='opus':before=control['summary']['opus_direct']
        else:before=full['summary'][k]
        after=sev['summary'][k+'_cal']
        row('calibrated',L[m] if j==0 else '',ARMS.get(k,'Opus Direct'),mean(before,'match_pair'),
            mean(after,'match_pair'),mean(before,'redirect_pair'),interval(after['redirect_pair']),
            mean(after,'redirect'),mean(after,'yes'))
    for k,z in costs.items():
        nn[m+'/ms/'+k]=num(z['median'])
        nn[m+'/ms/'+k+'/95']=num(z['p95'])
    nn[m+'/gpu']=stat['hardware'].replace('_',r'\_')
    for j,kind in enumerate(('matched','q4_direct','q4_rebind','opus_direct','opus_rebind','raw_direct','raw_rebind')):
        base=kind.split('_')[0]
        st=costs.get('ingest_'+base)
        rd=costs['read_'+kind]
        both=stat['projected_total_ms'][kind]
        for count,projected in both.items():
            nn[m+'/service/'+kind+'/'+count]=num(projected['median'],1)
        label={'matched':'Matched','q4_direct':'4-bit Direct','q4_rebind':'4-bit Rebind',
               'opus_direct':'Opus Direct','opus_rebind':'Opus Rebind','raw_direct':'Full Direct','raw_rebind':'Full Rebind'}[kind]
        fmt=lambda t:'--' if t is None else num(t['median'])+' / '+num(t['p95'])
        row('readcost',L[m] if not j else '',label,fmt(st),fmt(rd),*[num(both[str(i)]['median']) for i in (1,2,4,8)])
    aux=control['sizes']['opus']
    nn[m+'/opus_bytes']=num(aux['mean'],0)
    for k in ('direct','rebind'):
        nn[m+'/ms/'+k+'/delta']=num(stat['q4_minus_ms'][k]['opus_'+k]['median'],sign=True)
    for k in ('frames','prefix','short_read_positions','direct_read_positions','rebind_write_positions'):
        v=stat['dimensions'][k]
        nn[m+'/pos/'+k]=str(int(v['minimum']))+'--'+str(int(v['maximum'])) if v['minimum']!=v['maximum'] else str(int(v['maximum']))


def human(m,n,nn):
    data=get(m,'crowd_results')
    check=get(m,'overlap')
    flow=data['policy']
    tests=data['subsets']
    main=tests['primary']
    for k,v in tests.items():store(v,m+'/crowd/'+k,nn)
    col=main['summary']
    vals=main['contrasts']
    row('human',L[m],*[mean(col[k],'redirect_pair') for k in ('matched','text','swap_'+flow,flow)],
        interval(vals[flow+'-matched']['match_pair'],True),interval(vals[flow+'-matched']['redirect_pair'],True),
        interval(col[flow]['redirect']),tick(main['tests'][flow]['groups']['passed']))
    row('exchanged',L[m],interval(vals[flow+'-text']['redirect_pair'],True),
            interval(vals[flow+'-swap_'+flow]['redirect_pair'],True),
            interval(vals[flow+'-swap_'+flow]['redirect_pair'],True,'crossed'))
    words={'primary':'Unique','balanced':'Balanced','remaining':'Outside prior','unanimous':'Unanimous',
           'unique_remaining':'Unique, outside','all':'All, single'}
    for name,label in words.items():
        r=tests[name]
        metric='redirect' if name=='all' else 'redirect_pair'
        oldmetric='match' if name=='all' else 'match_pair'
        row('subset',L[m] if name=='primary' else '',label,r['n'],mean(r['summary']['matched'],oldmetric),
            *[mean(r['summary'][v],metric) for v in ('matched','text','full','rewrite','q4_early','rebind','direct')],
            interval(diff(r,flow+'-matched',metric),True))
    extra=get(m,'calibration_extra')['crowd']['primary']
    store(extra,m+'/cal_human',nn)
    for j,(name,v) in enumerate([('FSD known',check['fsd'][CAP]),('FSD withheld',check['fsd']['unseen_seq']),
             ('Human I',check['crowd']['new']),('Human II',check['crowd']['new_and_previous'])]):
        store(v,m+'/overlap/'+name.replace(' ','_'),nn)
        checks=v['tests'] if j<2 else v['tests'][flow]
        row('overlap',L[m] if not j else '',name,v['n'],mean(v['summary'][flow],'redirect_pair'),
             interval(diff(v,flow+'-matched','match_pair'),True),interval(diff(v,flow+'-matched'),True),tick(checks['groups']['passed']))
    raw=tests['all']['summary']
    nn[m+'/hum/frames']='--'.join(map(str,data['frames']))
    nn[m+'/hum/single_new']=mean(raw[flow],'redirect')


def packets(m,n,nn):
    d=get(m,'compact_comparison')
    assert d['policy']==get(m,'results')['policy']
    assert d['highlight']=='8_'+d['policy']
    store(d,m+'/packet',nn)
    if n:line('packet')
    for div in (1,2,4,8):
        size=get(m,'frame_pca')['width']*8/div/1024
        values=[]
        for method in ('rebind','direct'):
            key=f'{div}_{method}'
            code,opus='code'+key,'opus'+key
            v=diff(d,code+'-'+opus)
            values.extend([mean(condition(d,code)),mean(condition(d,opus)),interval(v,True)])
            if method==d['policy'] and div==8:
                for label,entry in (('delta',v),('P',condition(d,code)),('Opus',condition(d,opus)),
                           ('vs_raw',diff(d,code+'-raw_'+method)),('retention',diff(d,code+'-matched','match_pair'))):
                    store(entry,m+'/small/'+label,nn)
                assert d['tests'][key]['groups']['over_packet']==(v['groups'][0]>0.)
        row('packet',L[m] if div==1 else '',num(size).removesuffix('.0'),*values)


def words(m,n,nn):
    records=get(m,'open_results')['subsets']
    if n:
        for k in ('words','wordgroups','wordfull'):line(k)
    for k,t in records.items():
        store(t,m+'/word/'+k,nn)
        nn[m+'/word/'+k+'/n']=str(t['questions'])
    pri=records['primary']
    for j,arm in enumerate(('direct','rebind')):
        col=pri['summary'][arm]
        v=pri['contrasts']
        outcomes=pri['tests'][arm]
        main=outcomes['groups']
        row('words',L[m] if not j else '',arm.title(),interval(col['any']),
            *[interval(v[arm+'-'+k]['any'],True) for k in ('matched','text','swap_'+arm,'full')],tick(main['passed']))
        row('wordfull',L[m] if not j else '',arm.title(),*[mean(pri['summary'][k],'any') for k in
            ('matched','text','swap_'+arm,'full','rewrite')],*[mean(col,k) for k in
            ('literal','votes','exact_full','yesno','ended')],tick(outcomes['crossed']['passed']))
    for name,label in [('all','All'),('remaining','Outside prior'),('majority','Majority'),('unanimous','Unanimous')]:
        v=records[name]
        s=v['summary']
        row('wordgroups',L[m] if name=='all' else '',label,v['files'],v['questions'],v['clusters'],
            *[mean(s[arm],'any') for arm in ('matched','text','full','rewrite','rebind','direct')],
            '--' if 'mode' not in s['direct'] else mean(s['direct'],'mode'),
            interval(diff(v,'direct-matched','any'),True))


def lengths(m,n,nn):
    plan=obj(A/'position_lock.json')[m]
    f=get(m,'position_results')
    assert plan['policy']==f['policy'] and plan['winner']==f['winner']
    key=plan['winner']
    titles={'uniform':'Uniform','uniform_time':'Uniform + time','optimal':'Optimal',
               'optimal_time':'Optimal + time','full':'All frames'}
    size=lambda k:plan['full'] if k=='full' else int(k.split('_')[-1])
    name=lambda k:titles[k.rsplit('_',1)[0]] if k!='full' else 'All frames'
    nn[m+'/poschoice']=('Abstain' if key is None else name(key))
    nn[m+'/poslength']=('--' if key is None else str(size(key)))
    store(f,m+'/positions',nn)
    if n:
        for table in ('short','physical','positiondev'):line(table)
    for i,t in enumerate(sorted(set(size(k) for k in plan['table'] if k!='full'))):
        cells=[]
        for u in ('uniform','uniform_time','optimal','optimal_time'):
            tech=f'{u}_{t}'
            v=plan['table'][tech]
            cells.extend([num(v['paired']),num(v['U'],2) if tech!=key else r'\textbf{'+num(v['U'],2)+'}'])
        row('positiondev',L[m] if not i else '',t,*cells)
    times=f['costs']
    for j,k in enumerate(sorted((u for u in f['tests']),key=size)):
        v=f['summary'][k]
        info=f['contrasts'][k+'-matched']
        cap=plan['table'][k]['U']
        status=f['tests'][k]['groups']['passed']
        ticked=name(k)
        if k==key:ticked=r'\textbf{'+ticked+'}'
        row('short',L[m] if not j else '',size(k),ticked,num(cap,2),mean(v,'redirect_pair'),
             interval(info['match_pair'],True),interval(info['redirect_pair'],True),
             num(times['read_ms'][k]['median']),tick(status))
        row('physical',L[m] if not j else '',size(k),interval(v['redirect']),
            '--' if k=='full' else interval(diff(f,k+'-full'),True),interval(diff(f,k+'-pool'),True),
            num(times['read_ms'][k]['p95']),
            '--' if k=='full' else num(times['delta_ms'][k]['median'],sign=True),
            tick(f['tests'][k]['crossed']['passed']))
        nn[m+'/position_ms/'+k]=num(times['read_ms'][k]['median'])
        nn[m+'/position_U/'+k]=num(cap,2)


def allocation(m,n,nn):
    selection=obj(A/'factor_lock.json')[m]
    timing=get(m,'small_latency')
    results=get(m,'factor_results')
    assert selection['rule']==results['rule']==timing['read']
    full=8*get(m,'frame_pca')['width']
    report=results['conditions']
    store(report,m+'/factor',nn)
    if n:
        for table in ('factor','factorunseen','smallcost'):line(table)
    for part,study in report.items():
        chosen=selection['winner']
        assert chosen==study['winner'] and study['small']==selection['small']
        keys=['frame_8','pool_8','factor_8','frame_4','factor_4','frame_2','factor_2','frame_1']
        for i,k in enumerate(key for key in keys if key in study['summary']):
            div=k[-1]
            name=k.split('_')[0].title()
            size=num(full/int(div)/1024).removesuffix('.0')
            if k==chosen:
                name=r'\textbf{'+name+'}'
                nn[m+'/factor_recommend']=k.split('_')[0].title()+' '+size
            if k==study['small']:name+=r'$^\star$'
            dev=selection['table'][k]
            ref=study['contrasts'][k+'-matched']
            passed=study['tests'][k]['groups']['passed']
            perf=mean(condition(study,k))
            vals=[interval(ref[v],True) for v in ['match_pair','redirect_pair']]
            meta=[L[m] if i==0 else '',name,size]
            if part=='familiar':
                def delta(key):
                    value=k+'-'+key+'_'+div
                    return interval(diff(study,value),True) if value in study['contrasts'] else '--'
                row('factor',*meta,num(dev['U'],2),num(dev['paired']),perf,*vals,
                    delta('frame'),delta('opus'),tick(passed))
                nn[m+'/factor_dev/'+k+'/U']=num(dev['U'],2)
                nn[m+'/factor_dev/'+k+'/P']=num(dev['paired'])
            else:
                assert part=='unseen'
                row('factorunseen',*meta,perf,*vals,tick(passed),
                    *[lr(ref[v]['crossed']) for v in ('match_pair','redirect_pair')])
    for j,key in enumerate(('frame','factor','opus')):
        label=key.title()
        if key==timing['selected']:label=r'\textbf{'+label+'}'
        cells=[]
        for h in ('write_ms','read_ms'):
            for kind in ('median','p95'):
                val=num(timing[h][key][kind])
                cells.append(val)
                nn[m+'/smalltime/'+key+'/'+h+'/'+kind]=val
        totals=[]
        for count in ('1','2','4','8','16'):
            val=num(timing['projected_ms'][count]['total'][key]['median'])
            totals.append(val)
            nn[m+'/smalltime/'+key+'/total/'+count]=val
        row('smallcost',L[m] if j==0 else '',label,*cells,*totals)
    for q in ('storage','length'):
        stability=obj(A/'stability.json')['models'][m][q]
        for key in ('omit_fit','omit_group','groups','crossed'):
            data=stability[key]
            nn[m+'/'+q+'/stability/'+key]=(str(data['same']) if key.startswith('omit') else num(100*data['same']/data['samples']))


def screens(m,n,nn):
    base=get(m,'slot_screen')
    trace=get(m,'trace/pool/results')
    if n:
        line('kv')
        line('trace')
    for j,(name,label) in enumerate([('full','Whole prefix'),('unit4','Mean, 4'),('mass4','Mean + mass, 4'),
             ('outer4','Endpoints, 4'),('val4','Values, 4'),('fit4','Both, 4'),('edge4','Both + ends, 4'),
             ('fit8','Both, 8'),('fit16','Both, 16')]):
        z=base[name]
        v=z['unpacked_bytes']
        row('kv',L[m] if not j else '',label,'--' if not v else num(v/1024,0),
             *[num(z[r][k]['match_pair']) for r in ('direct','rebind') for k in ('raw','loo')],
             *[num(100*z[r]['agreement']) for r in ('direct','rebind')])
    jobs=[('States',trace,'opt'),('Descriptions',get(m,'trace/caption/results'),'caption'),
          ('Windows',get(m,'trace/window_generated/results'),'windows')]
    for i,(label,t,tag) in enumerate(jobs):
        if i:line('trace',r'\addlinespace[1.5pt]')
        for j,step in enumerate(sorted(map(int,t["results"]))):
            z=t['results'][str(step)]
            row('trace',L[m] if i==j==0 else '',label if not j else '',step,num(t['loss'][step],4),
                *[num(z[r][k]['match_pair']) for r in ('direct','rebind') for k in ('raw','offset')],
                num(t['paired_reference']['match_pair']))
        nn[m+'/'+tag+'_seconds']=num(t['timing'],2)
    report=obj(A/'window_checks.json')['models'][m]['generated']
    ceiling=obj(A/'threshold_ceilings.json')[m]['results']
    report_a=obj(A/'anchor_results.json')['models'][m]
    assert report_a['source']==hashlib.sha256((A/m/'anchored/complete.json').read_bytes()).hexdigest()
    for k in ('global_layout','by_stem'):
        nn[m+'/oracle/'+k]=num(max(ceiling[r][k]['accuracy'] for r in ('direct','rebind')),2)
    for name,v in report_a['rules'].items():
        nn[m+'/anchor/'+name]=num(v['paired'])
    nn[m+'/windows_best']=num(report['best'])
    nn[m+'/windows_distinct']=str(report['two_descriptions'])


def natural(nn):
    token=hashlib.sha256((A/'natural_plan.json').read_bytes()).hexdigest()
    checks=obj(A/'natural_checks.json')
    assert token==checks['plan']
    for i,m in enumerate(MODELS):
        q=get(m,'natural_results')
        fn=A/m/'natural_results.json'
        assert q['plan']==token and checks['files'][m]==hashlib.sha256(fn.read_bytes()).hexdigest()
        assert q['n']==198 and q['clusters']==99
        assert q['reference']==hashlib.sha256((A/m/'crowd_results.json').read_bytes()).hexdigest()
        key='natural/'+m+'/'
        store(q,key[:-1],nn)
        for k,v in {**q['restored']['counts'],**q['replay']}.items():nn[key+k]=f'{v:,}'
        if i:
            line('natural')
            line('natchecks')
        for j,(k,label) in enumerate((('frame','Frame'),('uniform','Constant'),('adaptive','Adaptive'),('opus','Opus'))):
            scores=q['summary'][k]
            tests=q['tests']
            assert scores['redirect_pair']==scores['match_pair']
            row('natural',L[m] if not j else '',label,mean(scores,'match_pair'),
                interval(diff(q,k+'-matched','match_pair'),True),interval(diff(q,k+'-matched'),True),
                interval(scores['redirect']),tick(tests['groups']['checks'][k]['passed']),
                tick(tests['crossed']['checks'][k]['passed']))
            row('natchecks',L[m] if not j else '',label,interval(diff(q,k+'-text'),True),
                interval(diff(q,k+'-swap_'+k),True),
                interval(diff(q,'adaptive-'+k),True) if k!='adaptive' else '--',
                interval(diff(q,'adaptive-'+k),True,'crossed') if k!='adaptive' else '--')


def response(nn):
    plan=A/'response_plan.json'
    data=obj(plan)
    assert data['groups']==list(range(12)) and len(set(data['bank']))==32
    needed=True
    for index,m in enumerate(MODELS):
        folder=A/m/'trace/response'
        assert (folder/'complete.json').is_file()==needed
        if not needed:break
        result=get(m,'trace/response/results')
        assert obj(folder/'complete.json')['job']['plan']==hashlib.sha256(plan.read_bytes()).hexdigest()
        assert result['manifest']==hashlib.sha256((folder/'complete.json').read_bytes()).hexdigest()
        gate=result['gate']
        assert gate['out_of']==192 and gate['passed']==(gate['target']-gate['final']<=9 and gate['final']>gate['warm'])
        for k in ('warm','final','target'):
            nn['response/'+m+'/'+k]=str(gate[k])
        nn['response/'+m+'/all']=str(result['all_improved'])
        nn['response/'+m+'/ms']=num(result['median_seconds'],2)
        if index:line('response')
        for k in data['spec']['keep']:
            r=result['results'][str(k)]
            row('response',L[m] if not k else '',k,num(r['loss'],4),
                 *[str(r[rule][adj]['hits']) for rule in ('direct','rebind') for adj in ('raw','offset')],
                 gate['target'])
        needed=gate['passed']


def family(m,n,nn):
    data=get(m,'transfer')['conditions']
    for j,tag in enumerate(('familiar','unseen')):
        r=data[tag]
        store(r,m+'/'+tag,nn)
        s=r['summary']
        row('families',L[m] if not j else '',('Known','Withheld')[j],mean(s['matched'],'match_pair'),
            mean(s['matched'],'redirect_pair'),mean(s['matched'],'row_ceiling'),mean(s['direct'],'redirect_pair'),
            mean(s['rebind'],'redirect_pair'),interval(diff(r,'rebind-matched','match_pair'),True),
            interval(diff(r,'rebind-matched'),True),interval(condition(r,'rebind','redirect')),tick(r['tests']['rebind']['groups']['passed']))
    v=get(m,'frame_pca')
    nn[m+'/bytes']=num(v['width']*8/1024).removesuffix('.0')



def finite_archive(m,n,nn):
    key=m+'/total'
    d=get(m,'total_results')
    cfg=obj(A/'collection_files.json')['models'][m][d['method']]
    assert cfg==d['archive']
    assert d['n']==80 and cfg['records']==320
    store(d,key,nn)
    tables=obj(A/'collections.json')['models'][m]
    for name,info in tables.items():
        assert info['total_bytes']==info['shared_bytes']+info['records']*info['record_bytes']
        path=m+'/storage/'+name+'/'
        for f in ('axes','record_bytes','total_bytes','shared_bytes','break_even'):
            nn[path+f]=f"{info[f]:,}" if info[f] is not None else 'none'
        nn[path+'percent']=num(info['percent'])
    timing=d['timing']
    nn[key+'/hardware']=timing['hardware'].replace('_',r'\_')
    for key0,entry in [('write',timing['write']),('read',timing['read']),
                       *[(t+'q',v) for t,v in timing['total'].items()]]:
        for name in ('code','opus','difference'):
            nn[key+'/'+key0+'/'+name]=num(entry[name]['median'],sign=name=='difference')
    # Timing columns are paired per-recording differences, never differences of medians.
    row('complete',L[m],d['method'].split('_')[0].title(),
        f"{cfg['total_bytes']:,}",num(tables[d['method']]['percent']),
        mean(condition(d,'code')),mean(condition(d,'opus')),interval(diff(d,'code-opus'),True),
        interval(diff(d,'code-matched','match_pair'),True),tick(d['tests']['groups']['code']['passed']),
        *[nn[key+'/'+u+'/difference'] for u in ('write','read','4q')])
    nn[key+'/decisions']=f"{d['repeat']['total']:,}"
    nn[key+'/flips']=f"{d['repeat']['total']-d['repeat']['identical']:,}"
    if m=='dasheng':
        x=get(m,'device_results')
        store(x,'repeat',nn)
        for k in ('same_audio','same_code','bytes_changed','total_bytes'):
            nn['repeat/'+k]=f"{x[k]:,}"
        for kind,stats in x['diagnostics'].items():
            for field in ('changes','total'):
                nn['repeat/'+kind+'/'+field]=f"{stats[field]:,}"
    dev=get(m,'adaptive_development')
    errors=obj(A/'adaptive_errors.json')[m]
    assert errors['n']==128 and dev['n']==16
    store(dev,m+'/adev',nn)
    if n:line('adevelopment')
    for j,(name,label) in enumerate([('matched','Matched'),('frame','Frame'),
                   ('uniform','Constant bits'),('adaptive','Variable bits'),('opus','Opus')]):
        stats=errors['summary'].get(name)
        row('adevelopment',L[m] if j==0 else '',label,
            num(stats['rank']) if stats and 'rank' in stats else '--',
            num(stats['relative']*100,2) if stats else '--',num(stats['mean_cos'],3) if stats else '--',
            mean(condition(dev,name,'match_pair')),mean(condition(dev,name)),
            '--' if not j else interval(diff(dev,name+'-matched','match_pair'),True),
            '--' if not j else interval(diff(dev,name+'-matched'),True))


def join_rows(nn):
    for k in ('primary','universal'):
        for i,(name,label) in enumerate(COHORTS.items()):
            if i:line(k,r'\addlinespace[2pt]')
            part=ROWS.pop(k+'_'+name)
            assert len(part)==2
            for j,entry in enumerate(part):
                line(k,(label if not j else '')+' & '+entry)
    for m in MODELS:
        if m!='qwen':line('choices')
        for d in ('8','4','2','1'):
            entries=ROWS.pop('choice_'+m+'_'+d)
            assert len(entries)==2
            for j,e in enumerate(entries):
                label=L[m] if not j and d=='8' else ''
                amount=nn[m+'/cap/'+d] if not j else ''
                line('choices',label+' & '+amount+' & '+e)
    for seed in (17,23,41,53,67,79):
        row('seeds',seed,*[nn[f'{m}/{seed}/{k}'] for m in MODELS for k in ('match_pair','redirect_pair')])
    for k in ('agree','balanced','oppose','matched','blind'):
        values=[]
        for m in MODELS:
            s=obj(A/'bounds_old.json')['prior'][m][k]
            values.extend([interval(s['S'],True),mean(s,'F'),mean(s,'R'),mean(s,'row_ceiling')])
        row('prior',k.title(),*values)


def assemble():
    nn={}
    o=old()
    (S/'first_numbers.tex').write_text(macros(o))
    for n,m in enumerate(MODELS):
        study(m,n,nn)
        selection(m,n,nn)
        comparisons(m,n,nn)
        human(m,n,nn)
        words(m,n,nn)
        packets(m,n,nn)
        finite_archive(m,n,nn)
        lengths(m,n,nn)
        allocation(m,n,nn)
        screens(m,n,nn)
        solution_table(m,n)
        disclosures(m,n,nn)
    for n,m in enumerate(('meralion','voxtral')):family(m,n,nn)
    natural(nn)
    response(nn)
    join_rows(nn)
    verdicts(nn)
    import transfer_tables
    transfer_tables.extend(sys.modules[__name__],nn)
    transfer_tables.paths(sys.modules[__name__],nn)
    transfer_tables.name_mix(sys.modules[__name__],nn)
    import prefix_tables
    prefix_tables.extend(sys.modules[__name__],nn)
    import suffix_tables
    suffix_tables.extend(sys.modules[__name__],nn)
    import aggregate_tables
    aggregate_tables.extend(sys.modules[__name__],nn)
    import field_tables
    field_tables.extend(sys.modules[__name__],nn)
    field_tables.accuracy(sys.modules[__name__],nn)
    field_tables.sessions(sys.modules[__name__],nn)
    field_tables.responses(sys.modules[__name__],nn)
    field_tables.agreement(sys.modules[__name__],nn)
    field_tables.reference_keys(sys.modules[__name__],nn)
    nn['poster/loss']=num(-get('qwen','results')['conditions']['unseen_seq']['contrasts']['rebind-matched']['match_pair']['mean'])
    proof=obj(A/'decisions.json')
    assert proof['lock']==STAMP and proof['primary']==CAP
    return nn,o


def needed(nn,oldn):
    # Save only the macros used in editable manuscript and poster source.
    import re
    keys=set()
    for f in S.glob('*.tex'):
        if f.name.endswith('numbers.tex') or f.name.endswith('_rows.tex'):continue
        keys.update(re.findall(r'\\rnum\{([^{}]+)\}',f.read_text()))
    missing=keys-nn.keys()-oldn.keys()
    assert not missing,sorted(missing)
    return {k:nn[k] for k in nn if k in keys}


def write_tables():
    nn,first=assemble()
    import figures
    figures.write(nn)
    used=needed(nn,first)
    for key,lines in ROWS.items():
        assert lines
        (S/(key+'_rows.tex')).write_text('\n'.join(lines)+'\n')
    (S/'numbers.tex').write_text(macros(used))
    print('Built',len(ROWS),'tables and',len(used),'numerical references')


def solution_table(m,index):
    d=get(m,'results')['conditions'][CAP]
    opt=get(m,'controls')
    ms=get(m,'latency_summary')['stage_ms']
    plan=obj(A/'budget_lock.json')[m]
    rates=get(m,'retention')
    keys=['rebind_1','direct_1']
    for i,key in enumerate(keys):
        r=rates['table'][key]
        typ=key.split('_')[0]
        label=typ.title()
        if typ==opt['policy']:label=r'\textbf{'+label+'}'
        row('solution',L[m] if i==0 else '','4-bit',label,num(r['bytes']/1024,0),num(plan['table'][key]['U'],2),
            num(r['paired']),interval(r['delta_old'],True),interval(r['delta_new'],True),
            num(ms['ingest_q4']['median']),num(ms['read_q4_'+typ]['median']))
    key=plan['choices']['worst']
    if key:
        r=rates['table'][key]
        tested=key in keys
        typ=key.split('_')[0]
        row('solution','','Selected',typ.title(),num(r['bytes']/1024).removesuffix('.0'),num(plan['table'][key]['U'],2),
            num(r['paired']),interval(r['delta_old'],True),interval(r['delta_new'],True),
            num(ms['ingest_q4']['median']) if tested else '--',
            num(ms['read_q4_'+typ]['median']) if tested else '--')
    use=opt['policy']
    for i,(method,label) in enumerate([('opus','Opus'),('raw','Full audio')]):
        k=method+'_'+use
        z=opt['contrasts'][k+'-matched']
        row('solution','',label,use.title(),num(opt['sizes']['opus']['mean']/1024,2) if i==0 else '--','--',
            mean(condition(opt,k)),interval(z['match_pair'],True),interval(z['redirect_pair'],True),
            num(ms['ingest_opus']['median']) if not i else '--',num(ms['read_'+k]['median']))
    if not index:line('solution')


def disclosures(m,index,nn,phases=('dev','test')):
    d=obj(A/'audit_plan.json')
    name=d['focus'][m]
    setting='Half, Rebind' if m=='qwen' else '4, Direct'
    family='storage' if m=='qwen' else 'length'
    for j,phase in enumerate(phases):
        f=obj(A/('audit_'+phase+'.json'))
        assert f['plan']==hashlib.sha256((A/'audit_plan.json').read_bytes()).hexdigest()
        v=f['models'][m]
        x=v['table'][family][name]
        g=x['exact']['guided']
        robust=x['robust']['guided']
        assert g['status']==x['status']
        a=v['summary']
        for key in ('ambiguous','optimal','methods','robust_abstentions'):
            nn[m+'/audit/'+phase+'/'+key]=str(a[key])
        nn[m+'/audit/'+phase+'/guided']=str(g['count'])
        nn[m+'/audit/'+phase+'/verdict']=g['status']
        row('disclosures',L[m] if not j else '',setting if not j else '',x['n'],
             num(x['initial']['high_pp'],2),num(x['loss_pp'],2),g['status'].title(),g['count'],
             x['exact']['width']['count'],num(x['random']['mean']),x['exact']['oracle'],
             robust['count'] if robust['status']!='unresolved' else '--')
    if not index:line('disclosures')


def verdicts(nn):
    for k,label in (('fsd','Sound swaps'),('human','Human questions')):
        f=obj(A/('verdict_'+k+'_report.json'))
        assert f['plan']==hashlib.sha256((A/'verdict_plan.json').read_bytes()).hexdigest()
        assert f['table']==hashlib.sha256((A/('verdict_'+k+'.json')).read_bytes()).hexdigest()
        if k=='human':line('verdict')
        for i,m in enumerate((*MODELS,'joint')):
            r=f['results'][m]
            a=r['guided']
            assert a['decision']==r['widest']['decision']==r['full']['decision']
            assert 0<=a['observed']<=r['informative']<=f['n']
            name='Both' if m=='joint' else L[m]
            row('verdict',label if i==0 else '',name,f['n'],a['decision'].title(),
                a['observed'],r['widest']['observed'],num(r['random']['median']).removesuffix('.0'))
            prefix='verdict/'+k+'/'+m+'/'
            nn[prefix+'asked']=str(a['observed'])
            nn[prefix+'decision']=a['decision']
            nn[prefix+'saved']=str(f['n']-a['observed'])


if __name__=='__main__':write_tables()

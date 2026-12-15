"""Progressive order and literal prefix lengths. The figure uses the first file in manifest order."""
from first import A,S,MODELS,num
import hashlib
import json


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def example(m):
    original=read(A/m/'adaptive_error_rows.json')['rows']
    prior=read(A/m/'progress_errors.json')['rows']
    assert len(original)==len(prior)==128
    yield from zip(original,prior,strict=True)


def paint(v,shade,x,y,w=2.8):
    return fr'\fill[{shade}] ({x:.2f},{y:.2f}) rectangle ++({w:.2f},{v:.2f});'


def plot():
    """A complete direction and a partial direction are distinguishable at each tier."""
    raw,row=next(example('qwen'))
    full=raw['adaptive']['right']
    assert raw['index']==0 and row['schedule']['1']['bits']==full
    cols=len(full)
    out=[r'\begin{tikzpicture}[x=1pt,y=1pt,every node/.style={font=\sffamily\scriptsize,text=navy,inner sep=0pt}]']
    stride=185/cols
    for i,d in enumerate((8,4,2,1)):
        base=112-i*32
        active=row['schedule'][str(d)]['bits']
        out.append(fr'\node[anchor=west] at (0,{base+10}) {{{32//d} KiB}};')
        for j,(b,w) in enumerate(zip(active,full)):
            x=33+j*stride
            out.append(paint(w*3.0,'gridcolor',x,base,stride*.77))
            if b:
                out.append(paint(b*3.0,'teal',x,base,stride*.77))
        out.append(fr'\draw[navy,line width=.35pt] (33,{base})--(218,{base});')
        out.append(fr'\node[anchor=west] at (223,{base+8}) {{{sum(u>0 for u in active)}}};')
    out.extend([r'\node[anchor=west] at (33,7) {1};',
        fr'\node[anchor=east] at (218,7) {{{cols}}};',
        r'\node at (126,7) {Component in file order};',r'\end{tikzpicture}'])
    (S/'planes_rows.tex').write_text('\n'.join(out)+'\n')


def distortion(t,nn):
    record=t.obj(A/'progress_dev.json')
    cert=t.obj(A/'plane_certificate.json')
    assert cert['source']==digest(A/'progress_dev.json')
    nn['prefix/equal']=str(sum(v['equal'] for v in cert['models'].values()))
    nn['prefix/total']=str(sum(v['checks'] for v in cert['models'].values()))
    for i,m in enumerate(MODELS):
        obj=record['models'][m]
        assert obj['passed'] and obj['source']==digest(A/m/'progress_errors.json')
        assert cert['models'][m]['headers']==digest(A/m/'plane_headers.json')
        old=t.get(m,'adaptive_error_rows')['rows']
        if i:t.line('planecpu')
        for j,d in enumerate((8,4,2)):
            v=obj['means'][str(d)]
            t.row('planecpu',t.L[m] if not j else '',num(old[0]['adaptive']['bytes']/1024/d,1),
                  *[num(100*v['loss'][k],2) for k in ('whole','planes','fresh')],
                  *[num(v['rank'][k],1) for k in ('whole','planes','fresh')],
                  str(v['optimal'])+'/128')
    plot()


def develop(t,nn):
    choice=t.obj(A/'prefix_choice.json')
    assert choice['pilot']==digest(A/'prefix_plan.json')
    for i,m in enumerate(MODELS):
        v=t.get(m,'prefix_development')
        assert v['plan']==choice['pilot'] and v['n']==16
        assert v['log']==digest(A/m/'prefix_dev/complete.json')
        t.store(v,'prefix/'+m+'/development',nn)
        raw=choice['rates'][m]
        assert raw=={k:r['match_pair']['mean'] for k,r in v['summary'].items()}
        nn['prefix/'+m+'/drift']=str(v['full_drift']['different'])
        nn['prefix/'+m+'/count']=f"{v['full_drift']['decisions']:,}"
        for k,text in [('whole','Complete'),('planes','Planes')]:
            t.row('planedev',t.L[m] if k=='whole' else '',text,
                  *[num(raw[k+str(d)],2) for d in (8,4,2)],
                  num(raw['adaptive'],2),num(raw['matched'],2),num(raw['matched']-5.,2))
        if not i:t.line('planedev')
    assert bool(choice['divisor'])==(A/'prefix_confirm.json').exists()
    if choice['divisor']:
        nn['prefix/divisor']=str(choice['divisor'])
        for m in MODELS:
            nn['prefix/'+m+'/KiB']=num(t.obj(A/'prefix_confirm.json')['lengths'][m]/1024,1)


def confirmed(t,nn):
    checks=t.obj(A/'prefix_checks.json')
    for j,m in enumerate(MODELS):
        v=t.get(m,'prefix_results')
        assert checks['reports'][m]==digest(A/m/'prefix_results.json')
        assert checks['plan']==v['plan']==digest(A/'prefix_confirm.json')
        if j:
            for key in ('planerate','planecheck','planeextra'):t.line(key)
        for key,text in (('repeat','Prior names'),('novel','New names')):
            r=v['conditions'][key]
            t.store(r,'prefix/'+m+'/'+key,nn)
            c=r['certificates']
            assert c['n']==4*r['n'] and 0<=c['equal']<=c['n']
            stem='prefix/'+m+'/'+key+'/'
            for key2 in ('equal','n'):nn[stem+key2]=str(c[key2])
            called=r['claims']['groups']
            t.row('planerate',t.L[m] if key=='repeat' else '',text,
                *[t.mean(r['summary'][k],'match_pair') for k in ('matched','adaptive','whole','planes','opus')])
            t.row('planecheck',t.L[m] if key=='repeat' else '',text,
                *[t.interval(t.diff(r,'planes-'+k,'match_pair'),True) for k in ('matched','adaptive','whole','opus')],
                t.tick(called['success']))
            t.row('planeextra',t.L[m] if key=='repeat' else '',text,t.interval(t.diff(r,'planes-matched'),True),
                t.interval(t.condition(r,'planes','redirect')),
                t.interval(t.diff(r,'planes-matched','match_pair'),True,'crossed'),
                t.interval(t.diff(r,'planes-adaptive','match_pair'),True,'crossed'),
                t.tick(r['claims']['crossed']['success']))


def extend(t,nn):
    distortion(t,nn)
    develop(t,nn)
    if (A/'prefix_confirm.json').exists():confirmed(t,nn)

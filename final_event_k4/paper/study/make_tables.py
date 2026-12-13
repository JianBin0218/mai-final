"""Regenerate numerical cells and plot coordinates in the paper and poster."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

P = Path(__file__).resolve().parent
K = P.parents[1]
D = K/'coupling'
M = ('Q','M')
PATH = dict(Q='qwen', M='dasheng')
FULL = dict(Q='Qwen2-Audio', M='MiDashengLM')
LABEL = dict(Q='Qwen', M='MiDasheng')
FRESH = ('agree','balanced','oppose','matched','blind')
ARMS = (*FRESH,'reference','full')
NAME = {**{k:k.title() for k in FRESH},'reference':'Original','full':'Full audio'}
SETS = [('FSD','seq',''), ('FSD','overlap','o'), ('ESC','seq','e'), ('ESC','overlap','eo')]
SEEDS = ('17','23','41','53','67','79')
COLORS = dict(agree='cool', balanced='ochre', oppose='warm', matched='slate',blind='quiet')
created = set()


def read(p):
    return json.loads(p.read_text())


def output(name, content):
    assert name not in created
    created.add(name)
    path = P/(name+'.tex')
    tmp = path.with_suffix('.part')
    tmp.write_text(content.strip()+'\n')
    tmp.replace(path)


def waveform():
    old = K / 'answer_binding/qwen/ESC-00.json.gz'
    assert hashlib.sha256(old.read_bytes()).hexdigest() == 'd8e2681cc79057871a7d4e62bfd3de3eb5b906b7fa504ee6e75c82c598228308'
    rec = json.loads(gzip.decompress(old.read_bytes()))['clips'][0]
    env = read(P/'envelope.json')
    assert rec['path'] == env['audio'] == 'final_event_k4/clips/test-00-02.wav'
    assert read(K/'waveform_sha256.json')['esc'][rec['path']] == env['sha256']
    sample = read(K/'clips.json')['test'][0]
    assert sample['path'] == rec['path']
    assert [r['category'] for r in sample['questions']] == ['vacuum_cleaner','crow','airplane','water_drops']
    assert [r['yes'] for r in sample['questions']] == [True,False,True,False]
    states = [r for r in rec['states'] if r['seed']==17 and r['w'] in (0,1)]
    assert len(states)==2
    for r in states:
        for t in (2,3):
            for o in (0,1):
                a,b = r['logits']['original'][f'canonical/{t}/{o}']
                assert ((a>=b) == (o==0)) == (r['w']==0)
    assert len(env['peaks'])==164 and max(env['peaks'])<=1
    marks = []
    for j,v in enumerate(env['peaks']):
        if v==0:
            continue
        y = 134
        x = (j+.5)*234/164
        col = 'cool' if j<82 else 'slate'
        marks.append(fr'\draw[{col},line width=1.04pt] ({x:.2f},{y-11*v:.2f})--({x:.2f},{y+11*v:.2f});')
    output('trace','\n'.join(marks))
    output('envelope_rows','\n'.join(r'\pulse{'+f'{j}'+'}{'+str(round(v,6))+'}{'+
                       ('cool' if j<82 else 'slate')+'}' for j,v in enumerate(env['peaks']) if v))


def walkthrough():
    """First group, first seed, first order. Keep writer text order fixed throughout."""
    source = D/'qwen'/'test'
    f = source/'FSD-00.json.gz'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==read(source/'complete.json')['files'][f.name]
    items = json.loads(gzip.decompress(f.read_bytes()))['clips']
    records = read(D/'mixtures.json')['FSD'][0]['clips']
    assert records[0]['stems']==records[4]['stems']==[
        'Can you hear an engine running?', 'Can you hear footsteps?',
        'Can you hear a cat meowing?', 'Can you hear someone breathing?']
    def choices(i, arm):
        c = items[i]
        assert c['path']==records[i]['path']
        assert records[i]['slots']==[i//4,2] and records[i]['timing']=='seq'
        policy = c['policy'][arm][0]
        assert policy['seed']==17
        def text(w):
            result = ''
            for j in (2,3):
                a,b = policy['core'][w][j][0]
                result += 'Y' if a>=b else 'N'
            return result
        return [text(0),text(1)]
    result = []
    signs = {}
    for arm in FRESH:
        a,b = [choices(i,arm) for i in (0,4)]
        def g(pair):
            return int(pair==['YY','NN'])-int(pair==['NN','YY'])
        v = (g(a)-g(b))/2
        result.append([NAME[arm],*(r'\textsf{'+s+'}' for s in a+b),mathtext(fmt(v,1))])
        signs[arm] = (a,b,v)
    # Required by the worked interpretation in the appendix and the oral guide.
    assert signs['oppose']==(['NN','YY'],['YY','NN'],-1)
    assert signs['blind']==(['YN','YN'],['YN','YN'],0)
    assert signs['balanced']==(['NY','NY'],['NY','NY'],0)
    assert signs['agree'][2]==.5 and signs['matched'][2]==.5
    rows('worked', result)


def audit_values(path):
    # The reference directions and precision checks are given in native units.
    manifest = read(path/'test/complete.json')
    directions = manifest['directions']
    cos = directions['cosines']
    a, b, c = cos[0][1], cos[0][2], cos[1][2]
    assert abs(directions['norm']**2 - (3+2*(a+b+c))/9)<1.e-5
    v = read(path/'precision.json')
    assert v['checked']==640*3*4*4*2 and v['design']==manifest['design']
    assert v['checksum']==hashlib.sha256((path/'precision.npz').read_bytes()).hexdigest()
    examples = read(path.parent/'counts.json')[path.name]['FSD_seq']['agree']
    fields = dict(first=a, second=b, third=c, norm=directions['norm'], disagreed=v['disagree'],
                  checked=v['checked'], forward=examples['F'], reverse=examples['R'])
    # Largest absolute difference over every corpus, timing and input condition.
    arrangements = [v['datasets'][tag][t] for tag,t,_ in SETS]
    fields['change'] = max(abs(row['est'][key+'_difference'][0])
                           for row in arrangements for key in ('intact','edit','sham','center'))
    for k in ('distance_error','donor_error','sham_leak','center_error'):
        fields[k] = max(row['relative'][k] for row in arrangements)
    return {k:[x] for k,x in fields.items()}


def prepare():
    banks, seeds, histories = {}, {}, {}
    numbers = read(D/'counts.json')
    score = hashlib.sha256((D/'score_design.json').read_bytes()).hexdigest()
    flags = read(D/'primary.json')
    for m in M:
        path = D/PATH[m]
        run = read(path/'summary.json')
        add = read(path/'source_change.json')
        speech = read(path/'domestic_summary.json')
        assert run['design']==add['design']==score
        assert speech['design']==hashlib.sha256((D/'domestic_lock.json').read_bytes()).hexdigest()
        assert run['replicates']==speech['draws']==20000
        for tag,t,suf in SETS:
            sample = run['datasets'][tag][t]
            data = sample['est']
            seeds[m+suf] = sample['seeds']
            for arm,values in add['datasets'][tag][t].items():
                for k,value in values.items():
                    prev = data[arm].setdefault(k,value)
                    assert all(abs(x-y)<1e-8 for x,y in zip(value,prev))
            banks[m+suf] = data
            for arm,count in numbers[PATH[m]][tag+'_'+t].items():
                for k in ('F','R'):
                    assert abs(count[k]/count['n']-data[arm][k][0])<1.e-9
                if arm=='reference':
                    assert abs((count['edit']-count['sham'])/count['layouts'] -
                               data[arm]['gain_joint'][0])<1.e-9
        for tag,letter in [('FSD','t'), ('ESC','et')]:
            banks[m+letter] = run['datasets'][tag]['seq_minus_overlap']
        banks[m]['audit'] = audit_values(path)
        banks[m+'d'] = speech['est']
        seeds[m+'d'] = speech['seeds']
        histories[m] = read(path/'training_summary.json')
        banks[m]['audit']['balancedfit']=[statistics.mean(
            x['final_assignment'] for x in histories[m]['balanced'])]
    for which,tests in flags.items():
        for k,result in tests.items():
            assert result == all(read(D/PATH[m]/'summary.json')['datasets']['FSD']['seq'][which][k] for m in M)
    return banks,seeds,histories


def fmt(v, scale=100, precision=1):
    v = round(v*scale,precision)
    if not math.isfinite(v):
        raise ValueError(v)
    return f'{v or 0.:.{precision}f}'


def mathtext(x):
    return r'\ensuremath{'+str(x)+'}'


def num(row, scale=100, precision=1):
    return mathtext(fmt(row[0],scale,precision))


def ci(row, cross=False, scale=100):
    i,j = (3,4) if cross else (1,2)
    return mathtext('['+fmt(row[i],scale)+r',\,'+fmt(row[j],scale)+']')


def interval(row):
    return num(row) + r'\,' + ci(row)


def posterinterval(row):
    def part(x):
        return fmt(x).replace('-','−')
    return part(row[0])+' ['+part(row[1])+', '+part(row[2])+']'


def body(cells):
    return ' & '.join(map(str,cells)) + r' \\'


def rows(name, data):
    output(name+'_rows','\n'.join(x if isinstance(x,str) else body(x) for x in data))


def panel(m, data, seeds):
    a = [r'\begin{scope}[shift={('+str(253*M.index(m))+',0)}]',
         r'\node[text=slate,font=\sffamily\bfseries\small] at (117,132) {'+FULL[m]+'};',
         r'\node[anchor=west,text=quiet] at (0,113) {Training};']
    for x,v in [(43,'-100'),(99,'0'),(155,'100')]:
        a.append(fr'\node[text=quiet] at ({x},113) {{\({v}\)}};')
        a.append(fr'\draw[slate!24,line width=.5pt] ({x},4)--({x},105);')
    for x,name in [(183,'S'),(210,'F'),(237,'R')]:
        a.append(fr'\node[text=quiet,anchor=east] at ({x},113) {{\({name}\)}};')
    a.append(r'\draw[slate!30] (0,43)--(237,43);')
    for arm,y in zip(FRESH,(94,75,56,30,11)):
        col = COLORS[arm]
        row = data[arm]
        def x(z):
            return f'{99+z*56:.3f}'
        a.append(fr'\node[anchor=west,text=slate] at (0,{y}) {{{NAME[arm]}}};')
        for sx in SEEDS:
            pt = x(seeds[arm][sx]['S'])
            a.append(fr'\fill[{col}!70] ({pt},{y-4}) circle (1.1pt);')
        dot, left, right = map(x,row['S'][:3])
        a.append(fr'\draw[{col},line width=1.4pt] ({left},{y+2})--({right},{y+2});')
        for v in (left,right):
            a.append(fr'\draw[{col},line width=.75pt] ({v},{y})--({v},{y+4});')
        a.append(fr'\filldraw[{col},draw=white,line width=.4pt] ({dot},{y+2}) circle (2.6pt);')
        for pos,name in [(183,'S'),(210,'F'),(237,'R')]:
            tint = col if name=='S' else 'slate'
            a.append(fr'\node[text={tint},anchor=east] at ({pos},{y}) {{'+num(row[name])+'};')
    return '\n'.join(a+[r'\end{scope}'])


def charts(b, seeds):
    output('effects_rows', '\n'.join(panel(m, b[m], seeds[m]) for m in M))
    lines = []
    for m in M:
        lines.append(r'\begin{scope}[shift={('+str(398*M.index(m))+',0)}]')
        lines.append(r'\axes{'+FULL[m]+'}')
        for i,arm in enumerate(FRESH):
            stats = b[m][arm]['S']
            vals = [str(i),NAME[arm],COLORS[arm],fmt(stats[0]).replace('-','−')]
            vals.extend(f'{116+102*(1+x):.3f}' for x in stats[:3])
            lines.append(r'\pointline{'+ '}{'.join(vals)+'}')
        lines.append(r'\end{scope}')
    output('posterplot_rows', '\n'.join(lines))
    rows('quality', [
        [NAME[arm]] + [num(b[m][arm][k]) for m in M for k in
                            ('match','match_pair','redirect','redirect_pair','both_correct','rank')]
        for arm in ARMS
    ])
    contrasts = [
        ('Agree', 'agree','S'), ('Oppose','oppose','S'),
        (r'Agree $-$ balanced','agree_minus_balanced','S'),
        (r'Balanced $-$ oppose','balanced_minus_oppose','S'),
        (r'Agree $-$ oppose','agree_minus_oppose','S'),
        r'\midrule',
        (r'Redirected pairs','balanced_minus_matched','redirect_pair'),
        (r'Matched pairs','balanced_minus_matched','match_pair')
    ]
    tab = []
    for item in contrasts:
        if isinstance(item,str):
            tab.append(item)
        else:
            name, arm, k = item
            row = [name]
            for m in M:
                z = b[m][arm][k]
                row.extend([num(z),ci(z),ci(z,True)])
            tab.append(row)
    rows('contrasts',tab)
    robustness, fits, swaps = [], [], []
    for m in M:
        if m=='M':
            for item in (robustness,fits,swaps):
                item.append(r'\midrule')
        for a in (*FRESH,'reference'):
            v = b[m][a]
            front = [LABEL[m] if a=='agree' else '',NAME[a]]
            robustness.append(front+[num(v[k]) for k in ('S','strict','other_layout','nontied',
                'alignment','forward_eight','reverse_eight','signed_sixteen')])
            fits.append(front+[num([seeds[m][a][s]['S']]) if s in seeds[m][a] else r'--'
                               for s in SEEDS]+[interval(v['S']),ci(v['S'],True)])
        for tag,t,suf in SETS:
            c = b[m+suf]
            front = [LABEL[m] if suf=='' else '',tag,'Seq.' if t=='seq' else 'Overlap']
            swaps.append(front+[num(c[a]['S']) for a in FRESH[:4]]
                         +[interval(c['agree_minus_oppose']['S']),num(c['full']['canonical']),
                           num(c['full']['both_correct'])])
    rows('checks',robustness)
    rows('seeds',fits)
    rows('timings',swaps)


def mechanism(b):
    joint, projected, readout, meaning, movement, diffusion = [], [], [], [], [], []
    for m in M:
        if m=='M':
            for rows_ in (joint,projected,readout,meaning,movement,diffusion):
                rows_.append(r'\midrule')
        for tag,t,suf in SETS:
            data = b[m+suf]
            ref = data['reference']
            prefix = [LABEL[m] if not suf else '',tag,'Seq.' if t=='seq' else 'Overlap']
            joint.append(prefix+[num(ref[k]) for k in ('S','axis_accuracy','edit_joint','sham_joint')]
                         +[interval(ref['gain_joint']),num(ref['gain_strict']),num(ref['both_correct']),
                           num(data['full']['both_correct'])])
            readout.append(prefix+[num(ref[k]) for k in ('redirect','ridge_intact','ridge_edit',
                'ridge_sham','ridge_center','edit_flip','ridge_flip')]+[interval(ref['center_minus_native'])])
            movement.append(prefix+[num(ref[k],1,2) for k in ('edit_common','edit_contrast','sham_common',
                'sham_contrast')]+[num(ref[k]) for k in ('redirect','rank','edit_rank','sham_rank')]
                +[num(data['full']['rank'])])
        for a in ('agree','balanced','oppose','matched','reference'):
            v = b[m][a]
            projected.append([LABEL[m] if a=='agree' else '',NAME[a],
                num(v['coord_gap'],1),num(v['coord_rank'])]+[num(v[k]) for k in
                ('alignment','P','H','interaction')]+[interval(v['adjusted']),
                num(v['gain_joint']),num(v['gain_inverse'])])
        ref = b[m]['reference']
        for form in ('present','absent','direct'):
            meaning.append([LABEL[m] if form=='present' else '',form.capitalize(),
                interval(b[m]['full'][form]),num(ref[form+'_accuracy']),
                interval(ref[form+'_read'])]+(
                    [num(ref[form+'_presence']),num(ref[form+'_truth']),
                     interval(ref[form+'_rank']),num(ref[form+'_written_S'])]
                     if form!='direct' else ['--']*4))
        for tag,suf in [('FSD','t'),('ESC','et')]:
            data = b[m+suf]
            diffusion.append([LABEL[m] if suf=='t' else '',tag,interval(data['full']['canonical']),
                interval(data['full']['both_correct']),interval(data['reference']['gain_joint']),
                interval(data['reference']['S'])])
    for title,items in [('joint',joint),('components',projected),('readout',readout),
                        ('polarity',meaning),('movement',movement),('timediff',diffusion)]:
        rows(title,items)


def domestic(b):
    tab = []
    for a in ARMS:
        row = [NAME[a]]
        for m in M:
            v = b[m+'d'][a]
            row += [interval(v['T'])]+[num(v[k]) for k in ('match','speech','speech_pair')]
        tab.append(row)
    rows('domestic',tab)


def training(hist):
    tab = []
    for a in FRESH:
        row = [NAME[a]]
        for m in M:
            assert tuple(str(q['seed']) for q in hist[m][a]) == SEEDS
            for k in ('last48_loss','final_assignment','match','redirect','S'):
                mean = statistics.mean(v[k] for v in hist[m][a])
                row.append(num([mean],1,3) if k=='last48_loss' else num([mean]))
        tab.append(row)
    rows('training',tab)


def numbers(b):
    # Fail the build on a missing or misspelled statistic in prose.
    keys = set()
    for path in P.glob('*.tex'):
        if path.stem not in ('numbers','trace') and not path.stem.endswith('_rows'):
            keys.update(re.findall(r'\\(stat|mci|cix|units|post|integerres|detailpct|postci)\{([a-zA-Z_/]+)\}',path.read_text()))
    text = ['\\newcommand{\\' + fn + r'}[1]{\ifcsname res'+fn+
            r'#1\endcsname\csname res'+fn+r'#1\endcsname\else\errmessage{No result for #1}\fi}'
            for fn in ['stat','mci','cix','units','post','integerres','detailpct','postci']]
    for fn,key in sorted(keys):
        model,arm,measure = key.split('/')
        row = b[model][arm][measure]
        formatters = dict(stat=num, mci=ci, cix=lambda r:ci(r,True),
                          units=lambda r:num(r,1,2), post=lambda r:fmt(r[0]).replace('-','−'),
                          postci=posterinterval, integerres=lambda r:f'{int(r[0]):,}', detailpct=lambda r:num(r,100,3))
        value = formatters[fn](row)
        text.append(r'\expandafter\def\csname res'+fn+key+r'\endcsname{'+value+'}')
    output('numbers','\n'.join(text))


def main():
    assert __debug__
    b, seeds, hist = prepare()
    waveform()
    walkthrough()
    charts(b, seeds)
    mechanism(b)
    domestic(b)
    training(hist)
    numbers(b)
    print('Verified and generated',len(created),'files')


if __name__ == '__main__':
    main()

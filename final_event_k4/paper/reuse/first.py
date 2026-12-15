"""Numbers and assignment plot from the completed experiment and independent bound counts."""
import csv,json
from pathlib import Path
import numpy as np
S=Path(__file__).resolve().parent
K=S.parents[1]
D=K/'coupling'
A=K/'reuse'
MODELS=('qwen','dasheng')
LABELS=('Qwen2-Audio','MiDashengLM')
METHODS=('agree','balanced','oppose','matched','blind')


def num(x,d=1,sign=False):
    if abs(x)<.5*10**(-d):x=0.
    return format(x,('+' if sign and x!=0 else '')+'.'+str(d)+'f')


def lr(x):
    return f"[{num(x[0])}, {num(x[1])}]"


def old():
    with (D/'results.csv').open(newline='') as f:
        data={(r['model'],r['condition'],r['metric']):r for r in csv.DictReader(f)
              if r['corpus']=='FSD' and r['timing']=='seq' and r['seeds']=='6'}
    bounds=json.loads((A/'bounds_old.json').read_text())['prior']
    def get(m,k,s):
        row=data[m,k,s]
        v=[float(row[z]) for z in ('estimate','source_low','source_high')]
        if k in METHODS and s in bounds[m][k]:
            assert np.isclose(v[0],bounds[m][k][s]['mean'],atol=1e-6)
        return v
    lines=[]
    nn={}
    for a in METHODS:
        for m in MODELS:
            for name in ('S','match_pair','redirect_pair'):
                v=get(m,a,name)
                nn[f'first/{m}/{a}/{name}']=num(v[0],sign=name=='S')
                nn[f'first/{m}/{a}/{name}/CI']=lr(v[1:])
            nn[f'first/{m}/{a}/cap']=num(bounds[m][a]['row_ceiling']['mean'])
    for y,m in enumerate(MODELS):
        for k,stat in [('agree_minus_oppose','S'),('balanced_minus_matched','match_pair'),
                       ('balanced_minus_matched','redirect_pair')]:
            v=get(m,k,stat)
            nn[f'first/{m}/{k}/{stat}']=num(v[0],sign=True)
            nn[f'first/{m}/{k}/{stat}/CI']=lr(v[1:])
        xx=64+220*y
        lines.append(r'\begin{scope}[shift={('+str(xx)+',0)}]')
        lines.append(r'\node[font=\sffamily\bfseries\small,text=navy] at (102,139) {'+LABELS[y]+'};')
        lines.append(r'\draw[gridcolor] (0,130)--(209,130);')
        for x,label in [(49,r'$100S$'),(130,'$M$'),(165,'$C$'),(197,'$P$')]:
            lines.append(r'\node[text=navy] at ('+str(x)+',120) {'+label+'};')
        for x,val in ((4,-80),(49,0),(94,80)):
            lines.append(r'\draw['+('graytext' if val==0 else 'gridcolor')+'] ('+str(x)+',13)--('+str(x)+',110);')
            lines.append(r'\node[text=graytext,font=\sffamily\scriptsize] at ('+str(x)+',5) {$'+str(val)+'$};')
        lines.append(r'\draw[gridcolor] (0,52)--(209,52);')
        for j,k in enumerate(METHODS):
            height=(102,82,62,41,21)[j]
            color={'agree':'teal','oppose':'orange','matched':'navy'}.get(k,'graytext')
            if y==0:
                lines.append(r'\node[text='+color+r',anchor=west,font=\sffamily\bfseries\footnotesize] at (-61,'+str(height)+') {'+k.title()+'};')
            est,lo,hi=get(m,k,'S')
            a,b,c=[49+x*45/80 for x in (est,lo,hi)]
            lines.extend([fr'\draw[{color},line width=1.3pt] ({b:.3f},{height})--({c:.3f},{height});',
                          fr'\fill[{color}] ({a:.3f},{height}) circle (1.9pt);'])
            if c-b>0.01:
                for xh in (b,c):
                    lines.append(fr'\draw[{color},line width=.7pt] ({xh:.3f},{height-3})--({xh:.3f},{height+3});')
            for x,w in ((130,'match_pair'),(165,'row_ceiling'),(197,'redirect_pair')):
                v=bounds[m][k][w]['mean']
                lines.append(r'\node[text='+('teal' if x==197 else 'navy')+'] at ('+str(x)+','+str(height)+') {'+num(v)+'};')
            lines.append(r'\node[text='+color+r',anchor=west,font=\sffamily\scriptsize] at (95,'+str(height)+') {$'+num(est,sign=True)+'$};')
        lines.append(r'\end{scope}')
    (S/'assignment_rows.tex').write_text('\n'.join(lines)+'\n')
    return nn


def macros(numbers):
    return ''.join(r'\expandafter\def\csname stat/'+k+r'\endcsname{'+str(v)+'}\n' for k,v in sorted(numbers.items()))


if __name__=='__main__':
    (S/'first_numbers.tex').write_text(macros(old()))

"""All coordinates represent actual scores. Draw charts in vector form with TikZ."""
import json
from pathlib import Path
from first import S,K,A,num,MODELS,LABELS


def read(m,n):
    return json.loads((A/m/(n+'.json')).read_text())


def save(key,lines):
    (S/(key+'_rows.tex')).write_text('\n'.join(lines)+'\n')


def dot(x,y,r,c):
    return fr'\fill[{c}] ({x:.4f},{y:.2f}) circle ({r}pt);'


def bar(x,y,w,h,c):
    return fr'\fill[{c}] ({x:.4f},{y:.3f}) rectangle ++({w:.4f},{h:.3f});'


def node(x,y,v,color='navy',align='center',style=r'\sffamily\footnotesize'):
    return fr'\node[font={style},anchor={align},text={color}] at ({x:.3f},{y:.2f}) '+'{'+str(v)+'};'


def scope(lines,dx):
    lines.append(r'\begin{scope}[shift={('+str(dx)+',0)}]')


def comparison():
    g=[]
    head=r'\sffamily\bfseries\small'
    sub=r'\sffamily\scriptsize'
    orders=[('matched','Matched'),('q4_early','Early 4-bit'),('rebind','Rebind'),('direct','Direct')]
    for j,m in enumerate(MODELS):
        data=read(m,'results')
        r=data['conditions']['familiar_seq']['summary']
        policy=data['policy']
        scope(g,65+220*j)
        g.append(node(101,120,LABELS[j],style=head))
        g.append(r'\draw[gridcolor] (-3,112)--(208,112);')
        g.extend([node(163,103,'Original',style=sub),node(196,103,'New',style=sub)])
        for v in (0,25,50,75,100):
            x=v*1.36
            g.append(fr'\draw[gridcolor] ({x:.3f},7)--({x:.3f},95);')
            g.append(node(x,103,v,style=sub,color='graytext'))
        for i,(arm,name) in enumerate(orders):
            y=82-i*22
            if j==0:g.append(node(-64,y,name,align='west',style=r'\sffamily\bfseries\footnotesize'))
            if arm==policy:g.append(bar(-4,y-9,212,18,'teal!9!white'))
            s=r[arm]
            a,b=s['match_pair']['mean'],s['redirect_pair']['mean']
            start=a*1.36
            end=b*1.36
            c='teal' if i>=2 else 'orange'
            g.append(fr'\draw[graytext,line width=.9pt] ({start:.4f},{y})--({end:.4f},{y});')
            g.append(fr'\draw[navy,fill=white,line width=1.1pt] ({start:.4f},{y}) circle (4.2pt);')
            g.append(dot(end,y,2.8,c))
            g.append(node(163,y,num(a)))
            g.append(node(196,y,num(b),color=c,style=r'\sffamily\bfseries\footnotesize'))
        g.append(r'\end{scope}')
    save('pairs',g)


def policy_poster():
    g=[]
    thick=r'\sffamily\bfseries\normalsize'
    small=r'\sffamily\small'
    for i,m in enumerate(MODELS):
        r=read(m,'results')
        primary=r['conditions']['familiar_seq']
        choice=r['policy']
        focus=primary['summary']
        scope(g,i*255)
        g.append(node(119,126,LABELS[i],style=r'\sffamily\bfseries\large'))
        for j,key in enumerate(('match_pair','redirect_pair')):
            height=101-j*61
            label='Original question' if not j else 'New question'
            g.append(node(0,height,label,align='west',color='navy',style=thick))
            for p,(variant,title,color) in enumerate((('matched','Matched','orange'),(choice,choice.title(),'teal'))):
                z=focus[variant][key]
                value=z['mean']
                y=height-18-p*18
                g.append(node(0,y,title,align='west',color=color,style=small))
                g.append(bar(62,y-5,134,10,'gridcolor!55!white'))
                g.append(bar(62,y-5,value*1.34,10,color))
                a,b=[62+q*1.34 for q in z['groups']]
                g.append(fr'\draw[navy,line width=.85pt] ({a:.3f},{y})--({b:.3f},{y});')
                for x in (a,b):
                    g.append(fr'\draw[navy,line width=.85pt] ({x:.3f},{y-2.7})--({x:.3f},{y+2.7});')
                g.append(node(239,y,num(value)+r'\%',align='east',color=color,style=thick))
        g.append(r'\end{scope}')
    save('poster_pairs',g)


def reversal_poster():
    g=[]
    prior=json.loads((A/'bounds_old.json').read_text())['prior']
    for j,m in enumerate(MODELS):
        scope(g,71+214*j)
        g.append(node(100,87,LABELS[j],style=r'\sffamily\bfseries\large'))
        g.append(r'\draw[graytext] (98,-1)--(98,76);')
        for i,label in enumerate(('Agree','Balanced','Oppose')):
            y=62-24*i
            s=prior[m][label.lower()]['S']['mean']
            if not j:g.append(node(-69,y,label,align='west',style=r'\sffamily\bfseries\normalsize'))
            c='teal' if i==0 else ('orange' if i==2 else 'graytext')
            width=.9*s
            g.append(bar(98,y-5,width,10,c))
            anchor='west' if width>=0 else 'east'
            g.append(node(98+width+(4 if width>=0 else -4),y,num(s,sign=True),color=c,align=anchor,style=r'\sffamily\bfseries\normalsize'))
        g.append(r'\end{scope}')
    save('poster_reversal',g)


def write(nn):
    comparison()
    policy_poster()
    reversal_poster()

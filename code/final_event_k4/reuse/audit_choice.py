"""Ask for only the orientations needed to resolve one empirical loss test.

Requires choose_record.py and the same count format. No numerical libraries.
Given an optional list of replies so far, return a verdict or the index of
the next row to annotate. Slot and orientation numbers start at zero.
"""
import argparse
import json
from pathlib import Path
from choose_record import choose,require


def inspect_table(data,name):
    base=choose(data)
    require(isinstance(name,str) and name in base['methods'],'Unknown method')
    pos=1+next(i for i,c in enumerate(data['candidates']) if c['name']==name)
    rows=[]
    for row in data['slots']:
        x,y=row[0],row[pos]
        a,b=x[0]-y[0],x[1]-y[1]
        guess2=2*a if x[0]>x[1] else (2*b if x[0]<x[1] else a+b)
        rows.append(((a,b),min(a,b),max(a,b),guess2))
    return rows,base['pairs']


def verdict(low,high,total):
    if 20*high<=total:return 'pass'
    if 20*low>total:return 'fail'
    return 'unresolved'


def ask(rows,total,revealed,errors=0,policy='guided'):
    """Extremize over hidden orientations and up to errors incorrect disclosures."""
    require(type(errors) is int and errors>=0,'Expected a nonnegative error allowance')
    require(policy in ('guided','width'),'Unknown ordering')
    require(isinstance(revealed,dict) and all(type(i) is int and 0<=i<len(rows) and
        type(v) is int and v in (0,1) for i,v in revealed.items()),'Invalid disclosures')
    low=high=forecast2=0
    decrease=[]
    increase=[]
    unused=[]
    for i,(options,lo,hi,hint2) in enumerate(rows):
        if i in revealed:
            value=options[revealed[i]]
            low+=value
            high+=value
            decrease.append(value-lo)
            increase.append(hi-value)
            forecast2+=2*value
        else:
            low+=lo
            high+=hi
            forecast2+=hint2
            if lo!=hi:unused.append(i)
    if errors:
        low-=sum(sorted(decrease,reverse=True)[:errors])
        high+=sum(sorted(increase,reverse=True)[:errors])
    status=verdict(low,high,total)
    output=dict(decision=status,observed=len(revealed),errors=errors,low=low,high=high,pairs=total,
                low_pp=100*low/total,high_pp=100*high/total,next_slot=None)
    if status!='unresolved' or not unused:return output
    expect_pass=(10*forecast2<=total)
    def priority(i):
        _,lo,hi,hint2=rows[i]
        width=hi-lo
        if policy=='width':return (width,-i)
        benefit2=2*hi-hint2 if expect_pass else hint2-2*lo
        return (benefit2,width,-i)
    output['next_slot']=max(unused,key=priority)
    return output


def interactive(data,method,replies,errors=0,policy='guided'):
    rows,total=inspect_table(data,method)
    require(isinstance(replies,list),'Expected a list of [slot, orientation] replies')
    observed={}
    for pair in replies:
        require(isinstance(pair,list) and len(pair)==2 and all(type(a) is int for a in pair),
                'Invalid [slot, orientation] reply')
        i,value=pair
        require(i not in observed,'Repeated slot')
        observed[i]=value
    return ask(rows,total,observed,errors,policy)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('counts',type=Path)
    parser.add_argument('method')
    parser.add_argument('--replies',type=Path,help='JSON list with observed [slot, orientation] pairs')
    parser.add_argument('--errors',type=int,default=0)
    parser.add_argument('--policy',choices=['guided','width'],default='guided')
    args=parser.parse_args()
    try:
        answers=[] if args.replies is None else json.loads(args.replies.read_text())
        out=interactive(json.loads(args.counts.read_text()),args.method,answers,args.errors,args.policy)
    except (ValueError,OSError) as err:
        parser.error(str(err))
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':main()

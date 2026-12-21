"""Select the lowest-cost eligible method using paired counts only.

Example: python3 choose_record.py qwen/storage_counts.json
Pure Python 3.10+. Input has no file names, questions, labels or logits.
"""
import argparse
import json
from pathlib import Path


def require(ok,message):
    if not ok:raise ValueError(message)


def choose(data):
    require(isinstance(data,dict) and set(data)=={'candidates','pairs_per_slot','slots'},'Unexpected fields')
    options=data['candidates']
    slots=data['slots']
    n=data['pairs_per_slot']
    require(type(n) is int and n>0,'Pairs per slot must be a positive integer')
    require(isinstance(options,list) and len(options)>0,'Empty method list')
    require(isinstance(slots,list) and len(slots)>0,'Empty sample')
    results={}
    for item in options:
        require(isinstance(item,dict) and set(item)=={'name','cost'},'Expected a name and an integer cost')
        name=item['name']
        require(isinstance(name,str) and name and name not in results,'Invalid method name')
        require(type(item['cost']) is int and item['cost']>0,'Cost must be a positive integer')
        results[name]=dict(cost=item['cost'],best=0,worst=0)
    for row in slots:
        require(isinstance(row,list) and len(row)==1+len(options),'Missing count pair')
        for pair in row:
            require(isinstance(pair,list) and len(pair)==2 and all(type(v) is int and v>=0 for v in pair)
                    and sum(pair)<=n,'Invalid count pair')
        for i,opt in enumerate(options,1):
            diffs=[row[0][j]-row[i][j] for j in (0,1)]
            values=results[opt['name']]
            values['best']+=min(diffs)
            values['worst']+=max(diffs)
    trials=n*len(slots)
    for item in results.values():
        item['low_pp']=100*item['best']/trials
        item['high_pp']=100*item['worst']/trials
        item['eligible']=item['worst']*20<=trials
    # min over the existing input order preserves the predeclared preference on ties.
    winner=min((k for k,x in results.items() if x['eligible']),key=lambda s:results[s]['cost'],default=None)
    return dict(selected=winner,limit_pp=5,pairs=trials,slots=len(slots),methods=results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('counts',type=Path)
    args=parser.parse_args()
    try:
        result=choose(json.loads(args.counts.read_text()))
    except (ValueError,OSError) as e:
        parser.error(str(e))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()

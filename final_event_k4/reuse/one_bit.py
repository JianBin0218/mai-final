"""Check a single conditional claim using four unordered response tables.

This standalone entry point imports only the numerical bound routine. No file
containing the actual old score or an answer key is needed to set the threshold.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import numpy as np
from aggregate_bound import BASE,UNIT,FITS,unpack,certify

POLICIES=('adaptive','half','selective')
MODES=('groups','crossed')
CELLS=[(m,c) for m in ('qwen','dasheng') for c in ('repeat','novel')]


def combine(cells):
    """A pooled old-score constraint implies all per-cell constraints.

    Each cell supplies a denominator, a maximum attainable old numerator and
    a sufficient integer percentage. Compute a sufficient pooled lower bound,
    rounding upward to the next tenth of a point.
    """
    assert cells and all(0<n and 0<=h<=n and 0<=v<=100 and n*v<=100*h
                         for n,h,v in cells.values())
    total=sum(n for n,h,v in cells.values())
    maximum=sum(h for n,h,v in cells.values())
    thresholds={k:Fraction(100*(maximum-h)+n*v,total) for k,(n,h,v) in cells.items()}
    hardest=max(thresholds.values())
    tenths=ceil(10*hardest)
    required=ceil(Fraction(total*tenths,1000))
    budget=maximum-required
    lower={k:Fraction(100*max(h-budget,0),n) for k,(n,h,v) in cells.items()}
    assert all(lower[k]>=v for k,(n,h,v) in cells.items())
    return dict(denominator=total,pooled_upper_units=maximum,pooled_upper=100*maximum/total,
                sufficient_tenths=tenths,sufficient_percent=tenths/10,needed_units=required,
                feasible=required<=maximum,
                cells={k:dict(total=n,maximum=h,needed=v,pooled_needed=float(thresholds[k]),
                              implied=float(lower[k])) for k,(n,h,v) in cells.items()})


def records(root):
    for m,part in CELLS:
        path=root/m/('aggregate_'+part+'.json')
        data=path.read_bytes()
        info=json.loads(data)
        n=128 if part=='repeat' else 64
        assert info['slots']==2*n
        yield m,part,unpack(info),info['bootstrap'],sha256(data).hexdigest()


def project(root,policies=POLICIES,saved=None):
    cells={}
    details={}
    for m,part,table,config,digest in records(root):
        key=m+'/'+part
        ref=table[BASE][...,1].sum(2)
        total=len(ref)*UNIT*FITS
        maximum=int(ref.max(1).sum())
        needed=0
        intervals={}
        for name in policies:
            intervals[name]={}
            for mode in MODES:
                if saved is None:
                    result=certify(table,name,config,None,mode)
                else:
                    assert saved[m][part]['file']==digest
                    result=saved[m][part]['tests'][name][mode]
                floor=result['sufficient_for_pass']
                if floor is None:
                    return dict(status='unresolved',candidate=name,cell=key,resampling=mode)
                assert result['at_sufficient_floor']['status']=='pass'
                assert result['at_sufficient_floor']['old_floor']==floor
                needed=max(needed,floor)
                intervals[name][mode]=result['at_sufficient_floor']
        cells[key]=total,maximum,needed
        details[key]=dict(sha=digest,policy=intervals)
    bound=combine(cells)
    status='conditional' if bound['feasible'] else 'unresolved'
    return dict(status=status,**bound,proof=details)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,help='parent of the qwen and dasheng packet directories')
    parser.add_argument('--selective',action='store_true',help='check only the adaptive suffix policy')
    parser.add_argument('--json',action='store_true',help='include all conservative endpoint bounds')
    opt=parser.parse_args()
    requested=('selective',) if opt.selective else POLICIES
    certificate=project(opt.folder,requested)
    if opt.json or certificate['status']!='conditional':
        print(json.dumps(certificate,indent=2,allow_nan=False))
        return
    print('Policies',', '.join(requested))
    for name,z in certificate['cells'].items():
        print(name,'needs',z['needed'],'percent, implied at least',int(1000*z['implied'])/1000)
    print('Is the pooled original Matched rate at least',
          f"{certificate['sufficient_percent']:.1f}% on these same files and fits?")
    print('Yes guarantees all three task checks in every cell for both resampling modes.')
    print('No does not settle the decision.')


if __name__=='__main__':
    assert __debug__
    main()

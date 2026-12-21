"""Preload the specified study analysis before unrelated model packages change sys.path."""
import importlib
from pathlib import Path
import runpy
import sys
from worker import A,K,check_guard
from design import read,sha
import analyze

PROGRAMS={
    'plane_read':('prefix_plan.json','code',(None,)),
    'followup_run':('followup_plan.json','files',('write','read','opus')),
    'followup_time':('followup_plan.json','files',(None,)),
    'prefix_score':('prefix_confirm.json','code',('prefix','wave'))
}


def entry(task,args):
    path,field,allowed=PROGRAMS[task]
    assert len(args)<=1 and (args[0] if args else None) in allowed
    script=A/(task+'.py')
    assert sha(script)==read(A/path)[field][script.name]
    assert Path(analyze.__file__).resolve()==(A/'analyze.py').resolve()
    return script


def check():
    # Recreate the ordering issue without loading a model.
    sys.path.insert(0,str((K/'cross_model').resolve()))
    from followup_design import stamp
    from ordering import trials
    assert trials is analyze.trials and importlib.import_module('analyze') is analyze
    for task,(path,key,allowed) in PROGRAMS.items():
        if (A/path).exists():
            for stage in allowed:entry(task,[] if stage is None else [stage])
    print('Study analysis resolved to',analyze.__file__,'follow-up',stamp())


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        check()
    else:
        check_guard()
        model,task,*args=sys.argv[1:]
        assert model in ('qwen','dasheng')
        script=entry(task,args)
        print('Running locked script',script.name,sha(script),'with analysis',sha(A/'analyze.py'),flush=True)
        sys.argv=[str(script),model,*args]
        runpy.run_path(str(script),run_name='__main__')

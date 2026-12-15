"""Load the reuse dispatcher before worker adds the earlier study to sys.path."""
from pathlib import Path
import runpy
import sys
import dispatch

ROOT=Path(__file__).resolve().parent
assert Path(dispatch.__file__).resolve()==ROOT/'dispatch.py'
assert dispatch.A.resolve()==ROOT
import same_encoder
assert same_encoder.dispatch is dispatch


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        import reply_admit
        assert reply_admit.run is same_encoder.run
        assert reply_admit.A.resolve()==dispatch.A.resolve()
        print('Dispatcher identity, device guard and reply protocol',reply_admit.tag())
    else:
        runpy.run_path(str(ROOT/'reply_admit.py'),run_name='__main__')

"""Run the two packet-based timing jobs serially on one physical device."""
import fcntl
import json
import os
import sys
from pathlib import Path
import dispatch
from same_encoder import run
from position_archive import verify

assert Path(dispatch.__file__).resolve() == Path(__file__).resolve().with_name('dispatch.py')


def finished(token):
    events = (dispatch.A / 'events.jsonl').read_text().splitlines()
    return [e for e in map(json.loads, events) if e['name'] == token and e['action'] == 'exit']


if __name__ == '__main__':
    assert __debug__ and os.sched_getaffinity(0) <= set(range(4))
    token, = sys.argv[1:]
    for m in ('qwen', 'dasheng'):
        verify(m, cache=True)
    with (dispatch.A / '.lock').open('a') as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        assert not finished(token)
        dispatch.start(mutex, 'position_retime', 'qwen', [], token)
    marker, = finished(token)
    assert marker['model'] == 'qwen' and marker['task'] == 'position_retime' and not marker['rc']
    run('dasheng', token, marker, 'position_retime', [])
    first, last = finished(token)
    assert first['uuid'] == last['uuid'] and first['runtime'] == last['runtime']

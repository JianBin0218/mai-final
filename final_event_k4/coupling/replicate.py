"""Run the original sequential dispatcher in a clean replication directory."""
import os
import sys
from pathlib import Path
import dispatch
from pairing import K, D, MODELS


def main():
    assert __debug__ and len(os.sched_getaffinity(0)) <= 4
    if not os.environ.get('MAI_MODEL_DIR'):
        raise SystemExit('Specify the pinned Qwen model directory in MAI_MODEL_DIR.')
    assert (Path(os.environ['MAI_MODEL_DIR'])/'manifest.json').exists()
    assert (K/'cache/dasheng/config.json').is_file()
    if (D/'primary.json').exists():
        raise SystemExit('Use prepare_run.py to create a separate output directory.')
    query = dispatch.query('gpu', ['index', 'compute_cap', 'memory.total'])
    indices = [r['index'] for r in query if r['compute_cap'] in {'8.6','8.9'}
               and int(r['memory.total']) >= 25000]
    if not indices:
        raise SystemExit('Original dispatcher needs a compatible GPU with at least 25,000 MiB.')
    reference = '5' if '5' in indices else indices[0]
    original = dispatch.select_card
    # Preserve account, lock and free-memory checks on machines with fewer devices.
    dispatch.select_card = lambda unused, job: original(reference, job)
    for phase in ('train','evaluate','domestic_eval'):
        sys.argv = [sys.argv[0], phase]
        dispatch.main()
    for model in MODELS:
        assert all((D/model/sub/'complete.json').exists() for sub in ('fit','test','domestic'))


if __name__ == '__main__':
    main()

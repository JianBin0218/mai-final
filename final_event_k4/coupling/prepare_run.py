"""Make a separate input-only checkout for GPU replication. Never edit the evidence archive."""
import argparse
from pathlib import Path
import shutil
from sources import D, K, read, sha
from verify_inputs import verify_inputs
from verify_reference import evidence

EXTRA = [
    'prepare.py', 'b2_train.py', 'bottleneck.py', 'count_evidence.py',
    'final_event_k4/setup_model.py', 'final_event_k4/requirements-study.txt',
    'final_event_k4/audit.json', 'final_event_k4/run.json',
    'final_event_k4/third_model/17/run.json', 'final_event_k4/third_model/fetch.py',
    'final_event_k4/third_model/gate.py', 'final_event_k4/cross_model/fetch_phi.py',
    'final_event_k4/model_panel/idle_gpu.py', 'final_event_k4/evidence_scope/same_card.py',
    'final_event_k4/evidence_scope/after_job.py', 'final_event_k4/polarity_transfer/stems.json',
    'final_event_k4/cache/repair_fresh/public.tsv',
    'final_event_k4/answer_binding/qwen/ESC-00.json.gz',
]


def inputs(with_fits=False):
    files = set(map(Path, read(D/'fit_design.json')['inputs'])) | set(map(Path, EXTRA))
    files.update(D.glob('*.py'))
    files.update(evidence())
    files.update(D / name for name in (
        'eligible.json', 'PROTOCOL.md', 'BRIDGE.md', 'DOMESTIC.md', 'SOURCE_CHANGE.md', 'PRECISION.md',
        'fit_design.json', 'read_design.json', 'domestic_plan.json', 'domestic_sources.json',
        'domestic_audio.json'))
    if with_fits:
        for model in ('qwen','dasheng'):
            folder = D/model/'fit'
            files.update(p for p in folder.rglob('*') if p.is_file() and p.suffix in {'.pt','.gz','.json'})
            assert (folder/'complete.json') in files
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--reuse-fits', action='store_true', help='Copy the six paired fits per model for each arm')
    args = parser.parse_args()
    verify_inputs()
    dst = args.destination.resolve()
    if dst.exists() or dst.is_symlink():
        raise SystemExit('Choose a new, empty location. The destination must not exist.')
    needed = inputs(args.reuse_fits)
    assert all(not p.is_absolute() and '..' not in p.parts and p.is_file() for p in needed)
    (dst/K/'tmp').mkdir(parents=True)
    for p in needed:
        new = dst/p
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, new)
        assert sha(p) == sha(new)
    print(f'Copied {len(needed)} inputs to {dst}')


if __name__ == '__main__':
    main()

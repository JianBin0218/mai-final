"""Prepare an input-only directory for repeating inference with frozen choices.

The target contains no new model responses from the released test. Its input
archive for the first study is deliberately retained as development material.
"""
import argparse,hashlib,json,os,runpy,sys
from pathlib import Path

K=Path('final_event_k4')
A=K/'reuse'
C=K/'cache/reuse'
S=K/'paper/reuse'
MODELS=('qwen','dasheng')
AUX={'reply_inputs.json','reply_streams.json','reply_annotations.json','reply_plan.json','field_plan.json','field_history.json','field.json','field_opus.json','suffix_plan.json','natural_streams.json','natural_plan.json','response_plan.json','prefix_confirm.json','prefix_plan.json','progress_dev.json','prefix_choice.json','reserve_activation.json','reserve.json','reserve_waves.json','reserve_streams.json','followup_choice.json','followup_plan.json',
     'background_plan.json','background_choice.json','background_confirm.json','sources.json','triads.json','pcm.json','rendered.json','exclusions.json','selection.sha256',
     'potential.json','lock.json','crowd.json','crowd_lock.json','offsets.json','open_lock.json',
     'open_prompts.json','open_references.json','family_lock.json','overlap_plan.json','streams.json',
     'budget_lock.json','compact.json','compact_lock.json','position_plan.json','position_lock.json',
     'factor_plan.json','factor_lock.json','audit_plan.json','audit_dev.json','verdict_plan.json'}
DEV=('budget_dev','positions_dev','factor_dev')


def inputs():
    # This set is independent of the content of previously captured fresh logits.
    module=runpy.run_path(str(S/'package.py'))
    base=module['files'](True)
    items={}
    for key,value in base.items():
        p=Path(key)
        if p in (Path('SHA256SUMS'),Path('README.md')):continue
        if S in p.parents and p.suffix not in ('.py','.sh'):continue
        if p.parent==A and p.suffix not in ('.md','.py','.sh') and p.name not in AUX:continue
        items[p]=value
    for m in MODELS:
        for f in ('complete.json','results.json'):
            p=A/m/'trace/pool'/f
            items[p]=p.read_bytes()
        for stage in DEV:
            d=A/m/stage
            if not (d/'complete.json').is_file():continue
            manifest=json.loads((d/'complete.json').read_text())['files']
            assert len(manifest)==32
            for name in ['complete.json',*manifest]:
                p=d/name
                items[p]=p.read_bytes()
                if name in manifest:assert digest(items[p])==manifest[name]
    for p in items:
        assert not p.is_absolute() and '..' not in p.parts
        if A in p.parents:assert not any(v in p.parts for v in ('encode','decode','crowd_encode','crowd_decode',
                     'reply_write','reply_read','reply_opus','field_write','field_read','field_opus','natural_write','natural_read','natural_opus','control_rates','control_opus','control_compact','positions_test','factor_test','one_device','total_read','adaptive_dev','reserve_read','reserve_write','reserve_opus',
                     'prefix_dev','short_prefix','short_wave','background_dev','background_novel','open_read','open_baseline'))
    return items


def digest(x):return hashlib.sha256(x).hexdigest()


def link_inputs(dst):
    # Share only existing inputs. The output packet and feature directories
    # themselves must be new. Keep a common account lock for the local system.
    required=[C/p for p in ('audio','mixtures','domestic')]
    optional=[C/p for p in ('reserve/audio','reserve/mixtures','reserve/streams','streams','packet_opus','crowd/audio','crowd/clotho_aqa_test.csv',
           'field/audio','field/qwen/opus','field/dasheng/opus',
           'reply/audio','reply/qwen/opus','reply/dasheng/opus',
           'crowd/clotho_aqa_metadata.csv','features/qwen/dev','features/dasheng/dev',
           'features/qwen/train','features/dasheng/train')]
    optional+=[K/'clips',K/'cache/coupling/mixtures',Path('.venv'),K/'tmp/panel-gpu.lock',
          A/'build/cuda13',A/'build/opus']
    optional.extend(K/'cache'/p for p in ('dasheng','dasheng_deps','phi_deps','panel/meralion',
                                         'panel_deps','voxtral','voxtral_deps'))
    for p in required:assert p.exists(),p
    names=[]
    for p in required+optional:
        if not p.exists():continue
        target=dst/p
        target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(p.resolve(),target_is_directory=p.is_dir())
        names.append(str(p))
    return names


def main():
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--local-inputs',action='store_true',help='reuse already prepared local read-only inputs and runtimes')
    args=parser.parse_args()
    if args.destination.exists() or args.destination.is_symlink():
        raise SystemExit('The destination must not exist.')
    dst=args.destination.resolve()
    if (dst==A.resolve() or A.resolve() in dst.parents) and not (A/'build').resolve() in dst.parents:
        raise SystemExit('Use a location outside the evidence folder.')
    paths=inputs()
    dst.mkdir(parents=True)
    for p,raw in paths.items():
        target=dst/p
        target.parent.mkdir(exist_ok=True,parents=True)
        with target.open('xb') as f:f.write(raw)
        assert digest(target.read_bytes())==digest(raw)
    (dst/K/'tmp').mkdir(exist_ok=True,parents=True)
    (dst/C).mkdir(exist_ok=True,parents=True)
    (dst/A/'build').mkdir(exist_ok=True)
    links=link_inputs(dst) if args.local_inputs else []
    receipt=dict(files={str(k):digest(v) for k,v in sorted(paths.items())},links=links)
    (dst/'replication.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print('Prepared',len(paths),'inputs and',len(links),'links in',dst)


if __name__=='__main__':main()

"""Secondary transfer to existing non-Qwen readers. Separate from the six-seed primary study."""
import sys,os
from worker import A,C,K,D
from design import groups,locked,ORIGINAL,sha,read,save
from sources import freeze
P=K/'model_panel'
FAMILIES=('meralion','voxtral')


def parts():
    for key,clips in groups():
        if key.startswith('home-'):continue
        part=clips[::2]
        assert len(part)==4 and all(c['timing']=='seq' for c in part)
        yield key,part


def packet(m,key):return C/'family'/m/(key+'.npz')


def inputs():
    files=[A/f for f in ('family_design.py','family_dispatch.py','family.py','family_report.py',
           'PORTABILITY.md','bounds.py','test_bounds.py')]
    files += [P/f for f in ('score.py','reference_models.py','transfer_panel.py','scorecard.csv')]
    files += [K/f for f in ('clips.json','waveform_sha256.json','third_model/gate.py','cross_model/transfer.py')]
    entries={}
    for m in FAMILIES:
        root=P/m
        gate=read(root/'dev_result.json')
        revision=read(root/'files.json')['revision']
        assert gate['paired']['full']==23/128 and gate['pass']==(m=='meralion')
        files.extend([root/'dev_result.json',root/'files.json'])
        for s in ORIGINAL:
            folder=root/str(s)
            ck=folder/'question.pt'
            record=read(folder/'run.json')
            assert record['revision']==revision and record['seed']==s and record['k']==4
            assert record['clips_sha256']==sha(K/'clips.json') and record['training']['steps']==384
            assert sha(ck)==record['training']['checkpoint_sha256']
            files.extend([ck,folder/'run.json'])
        entries[m]=dict(archived=revision,width=record['width'],old_gate=gate['pass'])
    return dict(primary=locked(),models=entries,seeds=list(ORIGINAL),read='rebind',
                groups=[k for k,_ in parts()],files={str(f):sha(f) for f in files})


def stamp():
    assert read(A/'family_lock.json')==inputs()
    return sha(A/'family_lock.json')


def basis(m):
    path=A/m/'frame_pca.npz'
    conf=read(A/m/'frame_pca.json')
    assert sha(path)==conf['sha'] and conf['samples']==6144 and conf['training']==sha(D/'training.json')
    return conf['sha']


if __name__=='__main__':
    freeze(A/'family_lock.json',inputs())
    print(stamp(),inputs()['models'])

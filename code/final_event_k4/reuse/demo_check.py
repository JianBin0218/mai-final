"""End-to-end check using only earlier development stimuli.

The public CLI runs one fresh process for writing and another for asking. Only
the binary archive stays in the scratch directory between these operations.
"""
import argparse,json,tempfile,subprocess,os,shutil
from pathlib import Path
from worker import A,C,D
from design import MODELS,save,sha,read

def invoke(*args):
    return json.loads(subprocess.check_output(['bash',str(A/'memory.sh'),*map(str,args)]))

def check_saved():
    """Audit earlier CLI output without reading waveforms or instantiating a model."""
    from capacity import selected
    c=read(D/'mixtures.json')['FSD'][0]['clips'][0]
    for m in MODELS:
        record=read(A/m/'example.json')
        assert (record['wave'],record['file'],record['truth'])==(c['wave'],c['path'],c['bits'])
        default=read(A/'lock.json')['choices'][m]['method']
        choice=read(A/'budget_lock.json')[m]['choices']['worst']
        method,div=selected(m) if choice else (default,1)
        cap=32768 if m=='qwen' else 28672
        assert record['smaller_is_recommendation']==(div>1)
        def check(header,fields,size,codec):
            d=record[header]
            assert len(bytes.fromhex(d['sha256']))==32 and d['frames']==record['write']['frames']
            for field in [header,*fields]:
                row=record[field]
                assert 'record' not in row and row['model']==m
                assert (row['bytes'],row['codec'],row['divisor'])==(size,codec,cap//size)
                assert row['sha256']==d['sha256']
                if 'answers' not in row:continue
                assert row['acoustic_inputs']==(4 if field=='short' else d['frames'])
                if field=='ask_word':
                    assert row['format']=='word' and row['method']=='direct'
                    [r]=row['answers']
                    assert r['question']=='Which animal can you hear?' and 1<=len(r['tokens'])<=8
                    continue
                alt=field=='ask_smaller'
                assert row['format']=='binary' and row['yes_option']==('B' if alt else 'A')
                assert row['method']==(method if alt and div>1 else default)
                for q,r in zip(c['stems'],row['answers'],strict=True):
                    l=list(r['raw_AB_logits'])
                    l[int(alt)]-=row['yes_logit_offset']
                    assert r['question']==q and r['yes_margin']==l[int(alt)]-l[int(not alt)]
                    assert r['letter']=='AB'[int(l[1]>l[0])]
                    assert r['answer']==('yes' if r['letter']==row['yes_option'] else 'no')
        check('write',['inspect','ask','ask_word','short'],cap,'frame')
        check('factor',['ask_factor'],cap//8,'factor')
        check('smaller',['ask_smaller'],cap//max(div,2),'frame')
        print(m,'verified four binary calls, one generation and three record variants')


def main():
    c=read(D/'mixtures.json')['FSD'][0]['clips'][0]
    assert sha(Path(c['path']))==c['wave']
    choices=read(A/'lock.json')['choices']
    from capacity import selected
    for m in MODELS:
        if (A/m/'example.json').exists():continue
        with tempfile.TemporaryDirectory(dir=C,prefix='check-') as name:
            work=Path(name)
            audio=work/'input.wav'
            packet=work/'record.bin'
            shutil.copyfile(c['path'],audio)
            encoded=invoke('write',m,packet,audio)
            audio.unlink()
            assert list(work.iterdir())==[packet]
            examined=invoke('inspect',m,packet)
            answered=invoke('ask',m,packet,*c['stems'])
            assert answered['method']==choices[m]['method']
            assert [x['question'] for x in answered['answers']]==c['stems']
            assert all(x['answer'] in ('yes','no') for x in answered['answers'])
            for stage in [examined,encoded,answered]:
                assert stage.pop('record')==str(packet)
                assert stage['sha256']==sha(packet)
                assert stage['bytes']==(32768 if m=='qwen' else 28672)
            assert encoded['frames']==examined['frames'] and encoded['rank']==examined['rank']
            word=invoke('ask',m,packet,'Which animal can you hear?','--format','word')
            assert word.pop('record')==str(packet) and word['sha256']==sha(packet)
            assert word['format']=='word' and word['method']=='direct' and 'yes_option' not in word
            assert len(word['answers'])==1 and 0<len(word['answers'][0]['tokens'])<=8
            short=invoke('ask',m,packet,*c['stems'],'--positions','4')
            assert short.pop('record')==str(packet) and short['sha256']==sha(packet)
            assert short['acoustic_inputs']==4 and short['method']==choices[m]['method']
            reduced=work/'factor.bin'
            coded=invoke('reduce',m,packet,reduced,'--codec','factor')
            assert coded['bytes']*8==encoded['bytes'] and coded['codec']=='factor'
            recommendation=read(A/'budget_lock.json')[m]['choices']['worst']
            method,div=selected(m) if recommendation else (choices[m]['method'],1)
            target=div if div>1 else 2
            small=work/'small.bin'
            shrunk=invoke('reduce',m,packet,small,'--divisor',target)
            assert shrunk['bytes']*target==encoded['bytes']
            assert shrunk['frames']==encoded['frames']
            packet.unlink()
            assert set(work.iterdir())=={small,reduced}
            test=invoke('ask',m,reduced,*c['stems'])
            assert test['codec']=='factor' and test['divisor']==8 and test['method']==choices[m]['method']
            for step in (test,coded):
                assert step.pop('record')==str(reduced) and step['sha256']==sha(reduced)
            reduced.unlink()
            assert list(work.iterdir())==[small]
            alt=invoke('ask',m,small,*c['stems'],'--yes-last','--rule','selected' if div>1 else 'policy')
            assert alt['yes_option']=='B' and alt['divisor']==target
            assert alt['method']==(method if div>1 else choices[m]['method'])
            for item in (shrunk,alt):
                assert item.pop('record')==str(small) and item['sha256']==sha(small)
            save(A/m/'example.json',dict(wave=c['wave'],file=c['path'],study='earlier FSD development',
                truth=c['bits'],write=encoded,inspect=examined,ask=answered,ask_word=word,
                short=short,factor=coded,ask_factor=test,smaller=shrunk,ask_smaller=alt,smaller_is_recommendation=div>1))
            print(m,answered['method'],[x['answer'] for x in answered['answers']],flush=True)
if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true',help='run missing examples using the single-device dispatcher')
    if parser.parse_args().live:main()
    check_saved()

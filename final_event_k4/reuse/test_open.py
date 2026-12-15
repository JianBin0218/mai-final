"""Synthetic checks of full-response evaluation, pairing and correct coverage."""
import unittest,collections,numpy as np
from open_report import normalized,example,score,COUNTS,summarize,read,A


def text(word):return dict(text=word,ended=True)


class WordTests(unittest.TestCase):
    def test_scoring(self):
        refs=['Eleven','9','eleven']
        assert normalized('  ELEVEN! ')=='11'
        assert normalized('a horse')=='a horse'
        assert normalized('ＦＩＶＥ')=='5'
        f=lambda word:score(text(word),refs,text('11.'))
        assert f('11')['any'] and not f('11')['literal'] and f('11')['votes']==2/3
        assert f('nine')['any'] and not f('nine')['exact_full']
        assert not f('there are eleven')['any'] and not f('eleven times')['any']
        assert not f('   ')['any'] and not f('…')['single']
        assert f('Yes.')['yesno'] and not f('yeah')['yesno']
        assert f('ELEVEN')['literal'] and f('Eleven!')['exact_full']

    def test_references(self):
        refs=read(A/'open_references.json')['answers']
        names=read(A/'open_prompts.json')
        assert all(len(n['questions'])==2 for n in names.values())
        assert len(refs)==473 and set(refs)==set(names)
        allvotes=[v for questions in refs.values() for r in questions for v in r]
        assert len(allvotes)==946*3
        assert all(normalized(v) for v in allvotes)
        print('Word counts',collections.Counter(len({normalized(x) for x in v}) for q in refs.values() for v in q))

    def test_cluster_alignment(self):
        cfg=dict(n=400,groups=2,seeds=7)
        old=['matched','text','swap_direct','swap_rebind']
        output={k:[text('wrong' if k in old else w) for _ in range(n*h) for w in ('Frog','Dog')]
                 for k,(n,h) in COUNTS.items()}
        items=[example(output,i,j,[t,t,'other']) for i in range(10) for j,t in enumerate(['frog','dog'])]
        src={i:dict(author=i) for i in range(10)}
        swaps={i:i^1 for i in range(10)}
        report=summarize(items,src,cfg,swaps)
        assert report['clusters']==5 and report['files']==10 and report['questions']==20
        assert report['tests']['direct']['groups']['passed']
        assert report['tests']['rebind']['crossed']['passed']
        assert report['summary']['matched']['any']['mean']==0
        assert report['summary']['direct']['any']['mean']==100
        other=summarize(items,src,cfg,majority=True)
        assert other['summary']['direct']['mode']['mean']==100
        assert np.isclose(other['summary']['direct']['votes']['mean'],200/3)
        first=output.copy()
        first['direct']=output['text']
        broken=[example(first,i,j,[t,t,'other']) for i in range(10) for j,t in enumerate(['frog','dog'])]
        report=summarize(broken,src,cfg,swaps)
        assert not report['tests']['direct']['groups']['passed']
        assert report['tests']['rebind']['groups']['passed']


if __name__=='__main__':unittest.main()

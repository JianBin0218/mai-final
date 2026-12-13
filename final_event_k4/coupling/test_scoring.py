"""Run the exact scoring path on a tiny CPU stand-in with independently indexed answers."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch

from pairing import D,SEEDS,ARMS,read
from read_plan import prompts
from evaluate import score_clip
from replay import interpret
from domestic_eval import score_record
from domestic_results import group
from unittest.mock import patch

class Mock:
    def __init__(self,c):
        self.prompts={}
        self.w=SimpleNamespace(load_state_dict=lambda x:setattr(self,'index',x))
        self.prefix=SimpleNamespace(cache_clear=lambda:None)
        def audio(_):
            return torch.full((4,4),-1.)
        audio.cache_clear=lambda:None
        self.audio=audio
        writers,readers=prompts(c)
        self.stems={s:(10*r+i) for r,qs in enumerate(writers) for i,s in enumerate(qs)}
        self.stems[None]=9
        self.prompts={s:100*f+10*j+o for f,b in enumerate(readers) for j,p in enumerate(b) for o,s in enumerate(p)}
    def write(self,path,questions):
        z=torch.zeros(len(questions),4,4)
        for j,q in enumerate(questions):
            z[j,0,0]=self.stems[q]
            z[j,0,1]=10*self.stems[q]
            z[j,0,2]=100*self.index
        return z
    def read(self,states,questions):
        return torch.tensor([[z.sum(),self.prompts[s]] for z,s in zip(states,questions)])

class Scoring(unittest.TestCase):
    def test_indexing(self):
        c=read(D/'mixtures.json')['FSD'][0]['clips'][0]
        x=Mock(c)
        d,u=torch.eye(16)[:2]
        ridge={s:(np.eye(16)[0],float(i*5)) for i,s in enumerate(c['stems'])}
        old=[(i,d,u,0.,ridge) for i in range(3)]
        fit={a:list(range(6)) for a in ARMS}
        # Like the speech fixture below, this test consumes no real audio.
        # restore.py --verify checks actual audio bytes separately.
        with patch('evaluate.sha',return_value=c['wave']):
            got,states=score_clip(x,c,fit,old,(d,u))
        self.assertEqual(got['full'][3][2][1],[-16.,321.])
        measured=interpret([got]*4)
        self.assertEqual(measured['blind']['S'].sum(),0.)
        self.assertEqual(measured['reference']['edit_joint'].shape,(3,))
        for a in ARMS:
            for seed,p in enumerate(got['policy'][a]):
                self.assertEqual(p['seed'],SEEDS[seed])
                for w in range(4):
                    v=9 if a=='blind' else w
                    original=11*v+100*seed
                    delta=0 if a=='blind' else (w^1)-w
                    for t in range(4):
                        for o in (0,1):
                            self.assertEqual(p['core'][w][t][o],[original,10*t+o])
                            if t//2!=w//2:
                                for z in (0,1):
                                    self.assertEqual(p['bridge'][w][z][t%2][o],[original+delta,10*t+o])
        self.assertEqual(states['ref'].shape,(3,3,4,16))
        for seed,p in enumerate(got['ref']):
            for w in range(4):
                for t in range(4):
                    for o in range(2):
                        for cond in range(3):
                            j=w if cond==0 else w^1
                            base=j+10*w+100*seed
                            self.assertEqual(p['core'][w][cond][t][o],[base,10*t+o])
                            if t//2==w//2: continue
                            for f in range(3):
                                self.assertEqual(p['read'][w][cond][f][t%2][o],[base,100*(f+1)+10*t+o])
                            expected=w if cond==2 else j
                            self.assertEqual(p['ridge'][w][cond][t%2],expected+5*t)
                            self.assertEqual(p['ridge'][w][3][t%2],5*t)
                        for f in range(2):
                            self.assertEqual(p['write'][f][w][t][o],[11*(w+10*(f+1))+100*seed,10*t+o])

    def test_natural(self):
        c=read(D/'domestic_sources.json')['groups'][0][0]
        fake=dict(stems=c['stems']+['Can you hear a test?'])
        x=Mock(fake)
        d,u=torch.eye(16)[:2]
        fake_inv={c['path'].split('/')[-1]:dict(wave='test')}
        old=[(i,d,u,0.,None) for i in range(3)]
        fit={a:list(range(6)) for a in ARMS}
        with patch('domestic_eval.sha',return_value='test'):
            result=score_record(x,c,fake_inv,fit,old)
        self.assertEqual(result['policy']['oppose'][4]['core'][1][2][1],[411.,21.])
        self.assertEqual(result['reference'][2]['core'][1][0][1][0],[201.,10.])
        self.assertEqual(group([result]*4)['blind']['T'].sum(),0.)

if __name__=='__main__':
    unittest.main()

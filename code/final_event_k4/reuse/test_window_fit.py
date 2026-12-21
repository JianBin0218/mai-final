"""Verify gradients and computation on a toy CPU decoder with no study prompts."""
from functools import lru_cache
import torch
from test_open_forward import Synthetic
from window_fit import divide,observations,forward,halves,compare,fit,layout,time_weights


class Tiny(Synthetic):
    def __init__(self):
        super().__init__()
        self.m.embed=self.m.lm.get_input_embeddings()
        self.head=self.m.lm.lm_head.weight[[11,25]]

    @lru_cache(None)
    def template(self,text,with_audio=True):
        return super().template(text or 'x',with_audio)


@torch.no_grad()
def check():
    torch.manual_seed(14212)
    x=Tiny()
    writer=dict(tokens=torch.randn(4,64)*.025)
    before={k:v.clone() for k,v in x.m.lm.named_parameters()}
    for n in (31,32):
        a=torch.randn(n,64)*.025
        p,tests,w=observations(x,'qwen',a,writer,'generated')
        assert len(w)==2 and len(tests)==3
        first,last=divide(a)
        assert torch.equal(torch.cat([first,last]),a)
        y,z=halves(x,p,tests[1],a,True)
        assert z.shape==(2,2)
        assert compare((y,z),(y,z),time_weights(tests[1])).abs().max()==0
        for k,part in enumerate((first,last)):
            h,m=forward(x,p,tests[1],part[None],True)
            torch.testing.assert_close(h[0],y[k],atol=1.e-4,rtol=.001)
            torch.testing.assert_close(m[0],z[k],atol=1.e-5,rtol=.001)
            t=tests[1][0]
            plain=x.m.lm.model(inputs_embeds=torch.cat([p,part,t])[None]).last_hidden_state[0,-1]
            r=x.head@plain
            torch.testing.assert_close(m[0,0],torch.tanh((r[0]-r[1])/4),atol=1.e-5,rtol=.001)
    z,curve,w=fit(x,'qwen',a,writer,layout('generated',24))
    g,c,empty=fit(x,'qwen',a,writer,layout('generic',24))
    assert not empty and len(w)==2 and set(z)==set(g)=={0,8,12,24}
    assert torch.equal(z[8],g[8]) and torch.equal(curve[:9],c[:9])
    assert all(v.shape==(4,64) for v in z.values())
    assert curve[0,0]>curve[-1,0] and c[0,0]>c[-1,0]
    assert (c[:,2]==0).all() and curve[:,2].sum()>0
    assert (curve[:9,1:]==0).all() and (curve[9::2,1]>0).all()
    for k,v in x.m.lm.named_parameters():
        assert v.grad is None and torch.equal(v,before[k])
    print('Whole and partial views, left/right margins, common initialization and frozen weights verified.')


if __name__=='__main__':check()

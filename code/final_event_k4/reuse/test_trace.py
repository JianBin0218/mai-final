"""Independent-record and gradient tests on a synthetic frozen causal LM."""
from types import SimpleNamespace
from functools import lru_cache
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from trace_memory import fit,begin


class Dummy:
    @lru_cache(None)
    def template(self,text):
        return self.pre,self.m.embed(torch.tensor([ord(s)%100 for s in (text or 'x')]))


@torch.no_grad()
def test():
    torch.manual_seed(273)
    cfg=Qwen2Config(hidden_size=64,intermediate_size=128,num_hidden_layers=6,num_attention_heads=4,
        num_key_value_heads=2,vocab_size=128,attn_implementation='sdpa')
    lm=Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
    x=Dummy()
    x.m=SimpleNamespace(lm=lm,embed=lm.get_input_embeddings())
    x.pre=torch.randn(3,64)*.02
    x.dtype=torch.float32
    weight=dict(tokens=torch.randn(4,64)*.02)
    a=torch.randn(2,32,64)*.02
    base={k:v.clone() for k,v in lm.named_parameters()}
    cfg=dict(lr=.05,start='pool',steps=16,keep=[0,16])
    record,h=fit(x,a,weight,cfg)
    solo,one=fit(x,a[:1],weight,cfg)
    assert record[16].shape==(2,4,64) and (h[:,-1]<h[:,0]).all()
    torch.testing.assert_close(record[16][:1],solo[16],atol=1.e-5,rtol=.001)
    torch.testing.assert_close(one,h[:1])
    assert (begin(a,'distinct')[:,:,None]==a[:,None]).all(-1).any(-1).all()
    for k,v in lm.named_parameters():
        assert v.grad is None and torch.equal(v,base[k])
    print('Four embeddings, frozen model, independent optimizations and decreasing residuals passed.')


if __name__=='__main__':test()

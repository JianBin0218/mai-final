"""Small synthetic Qwen2 compatibility test, without a GPU or a pretrained model."""
from types import SimpleNamespace
from functools import lru_cache
import torch
import numpy as np
from transformers import Qwen2Config,Qwen2ForCausalLM
from reader import run,prefix,direct,write_states
from slots import spans,shrink,catkv,fixed_probes,shared_prefix,direct_and_write,match


class Dummy:
    @lru_cache(None)
    def template(self,text):
        return self.pre,self.m.embed(torch.tensor([ord(s)%100 for s in (text or 'x')]))
    read=run.Experiment.read


@torch.no_grad()
def check():
    torch.manual_seed(2)
    for h in (2,4):
        cfg=Qwen2Config(hidden_size=64,intermediate_size=128,num_hidden_layers=3,num_attention_heads=4,
                        num_key_value_heads=h,vocab_size=128,attn_implementation='sdpa')
        lm=Qwen2ForCausalLM(cfg).eval()
        x=Dummy()
        x.m=SimpleNamespace(lm=lm,embed=lm.get_input_embeddings())
        x.pre=torch.randn(7,64)
        x.head=lm.lm_head.weight[:2]
        x.device='cpu'
        x.dtype=torch.float32
        a=torch.randn(51,64)
        weights=[dict(tokens=torch.randn(4,64),bias=torch.rand(64),scale=torch.rand(64)) for _ in range(2)]
        qs=['what','how','q','xyz']
        cache=prefix(x,a)
        ref=shared_prefix(x)
        p=len(x.pre)+len(a)
        u,z=direct_and_write(x,cache,qs,weights,p,None)
        torch.testing.assert_close(u,direct(x,a,qs))
        torch.testing.assert_close(z,write_states(x,cache,qs,weights))
        query=fixed_probes(x,cache,weights[0])
        k=shrink(cache,len(a),spans(len(a),len(a)))
        u2,z2=direct_and_write(x,catkv(ref,k),qs,weights,p,[1]*len(a))
        torch.testing.assert_close(u,u2)
        torch.testing.assert_close(z,z2)
        for n in (4,8):
            edges=spans(len(a),n,True)
            hyp=shrink(cache,len(a),edges,query)
            assert hyp.shape==(3,2,h,n,16)
            direct_and_write(x,catkv(ref,hyp),qs,weights,p,np.diff(edges).tolist())
            # If every key/value in a cell is identical, the log-mass correction is exact.
            full=hyp.repeat_interleave(torch.tensor(np.diff(edges)),dim=-2)
            ut,zt=direct_and_write(x,catkv(ref,full),qs,weights,p,None)
            uc,zc=direct_and_write(x,catkv(ref,hyp),qs,weights,p,np.diff(edges).tolist())
            torch.testing.assert_close(ut,uc)
            torch.testing.assert_close(zt,zc)
    print('Full-cache identity, grouped keys, causal masks and exact repeated positions passed.')


if __name__=='__main__':check()

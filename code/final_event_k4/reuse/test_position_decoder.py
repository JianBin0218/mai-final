"""A small CPU model checks the physical token counts and attention layout."""
from types import SimpleNamespace
import numpy as np
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from test_slots import Dummy
from reader import direct,ask
from memory import write_record,unpack
from acoustic import state
from positions import plan,uniform,average
from position_decoder import unpack_coefficients,summarize,read


@torch.no_grad()
def checks():
    torch.manual_seed(344)
    for m,t in [('qwen',256),('dasheng',51)]:
        bank=state(m,'cpu')
        d=len(bank['center'])
        x=torch.randn((t,d)).bfloat16()
        packet=write_record(x,bank)
        coeff=unpack_coefficients(packet,bank)
        full=unpack(packet,bank)
        inputs=[f'optimal_time_{n}' for n in (4,16,t)]+['uniform_8']
        for k,z,edges,timed in summarize(coeff,bank,inputs):
            n=int(k.split('_')[-1])
            assert z.shape==(n,d)
            if n==t:
                torch.testing.assert_close(z,full)
            else:
                reconstructed=coeff@bank['basis'][:,:coeff.shape[1]].numpy().T+bank['center'].numpy()
                orig=average(reconstructed,edges)
                assert np.max(np.abs(orig-z.float().numpy()))<0.04
            assert timed==('time' in k)
        assert all(np.diff(plan(coeff,[4])[4])>0)
    for heads in [2,4]:
        config=Qwen2Config(hidden_size=64,intermediate_size=160,num_hidden_layers=2,
                num_attention_heads=4,num_key_value_heads=heads,vocab_size=128,attn_implementation='sdpa')
        net=Qwen2ForCausalLM(config).eval()
        x=Dummy()
        x.m=SimpleNamespace(lm=net,embed=net.get_input_embeddings())
        x.pre=torch.randn((7,64))
        x.head=net.lm_head.weight[:2]
        x.device='cpu'
        x.dtype=torch.float32
        weights=[dict(tokens=torch.randn(4,64),scale=torch.rand(64),bias=torch.rand(64)) for _ in range(2)]
        a=torch.randn((4,64))
        qs=['who','time','FOG','how are you']
        lengths=[]
        def seen(module,inp):
            lengths.append(inp[0].shape[1])
        h=net.model.layers[0].register_forward_pre_hook(seen)
        for rule in ('direct','rebind'):
            ordinary=read(x,a,qs,weights,[0,1,2,3,4],False,rule)
            timed=read(x,a,qs,weights,[0,1,2,3,4],True,rule)
            ref=direct(x,a,qs)[None] if rule=='direct' else ask(x,a,qs,weights)
            torch.testing.assert_close(ordinary,timed)
            torch.testing.assert_close(ordinary,ref)
            lengths.clear()
            edges=uniform(256,4)
            shorter=read(x,a,qs,weights,edges,True,rule)
            assert max(lengths)<120 and not torch.allclose(shorter,ordinary)
            solo=read(x,a,qs[1:2],weights,edges,True,rule)
            torch.testing.assert_close(solo,shorter[:,1:2])
        h.remove()
    print('Projection, unshortened identity, four positions, grouping and independent prompts passed.')


if __name__=='__main__':checks()

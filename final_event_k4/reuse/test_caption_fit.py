"""Check the four-position experiment with a frozen CPU model."""
import torch
from caption_fit import PROMPTS,observations,signals,fit
from test_open_forward import Synthetic
from open_design import INSTRUCTION
from positions import uniform


@torch.no_grad()
def check():
    torch.manual_seed(411)
    x=Synthetic()
    x.m.embed=x.m.lm.get_input_embeddings()
    a=torch.randn(53,64)*.04
    p=dict(tokens=torch.randn(4,64)*.035)
    original={k:v.clone() for k,v in x.m.lm.state_dict().items()}
    pre,tails,words=observations(x,'qwen',a,p)
    g,_=signals(x,(pre,tails,words),a)
    pos=0
    for i,(prompt,r) in enumerate(zip(PROMPTS,words)):
        ids=r['ids']
        assert g[pos:pos+len(ids)].argmax(-1).tolist()==ids
        pos+=len(ids)
        _,v=x.template(prompt+INSTRUCTION)
        assert len(v)+len(ids)-1==len(tails[i])
    h=[]
    def count(module,inp):h.append(inp[0].size(1))
    hook=x.m.lm.model.layers[0].register_forward_pre_hook(count)
    signals(x,(pre,tails,words),a[:4],uniform(len(a),4))
    hook.remove()
    assert h==[len(pre)+4+max(map(len,tails))]
    output,log,_=fit(x,'qwen',a,p,20,[0,10,20])
    assert output[20].shape==(4,64) and log[-1,0]<log[0,0]
    assert all(torch.equal(ref,x.m.lm.state_dict()[k]) for k,ref in original.items())
    assert all(t.grad is None for t in x.m.lm.parameters())
    print('Autoregressive alignment, frozen weights, four inputs and decreasing loss verified.')


if __name__=='__main__':check()

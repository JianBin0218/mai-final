"""Independent single-sequence values, KL gradient, optimizer checks and exact warm-start agreement."""
from worker import A
from test_window_fit import Tiny
from reader import run,write_states,prefix
import torch
from response_fit import observe,transfer,warm,fit
from response_probes import QUESTIONS,config,batches
from trace_memory import fit as prior


def main():
    torch.manual_seed(4949)
    x=Tiny()
    param=dict(tokens=torch.randn(4,64)*.03,scale=torch.full((64,),.022),bias=torch.randn(64)*.003)
    audio=torch.randn(19,64)*.025
    prefix_values=prefix(x,audio)
    qs=list(QUESTIONS[::9])
    feat,margin=observe(x,audio,param,qs)
    original=write_states(x,prefix_values,qs,[param])[0]
    check=[]
    for i,q in enumerate(qs):
        values=[]
        pre,tail=x.template(q)
        simple=x.m.lm.model(inputs_embeds=torch.cat((pre,audio,tail,param['tokens']))[None],
                            use_cache=False).last_hidden_state[0,-4:]
        torch.testing.assert_close(simple*param['scale']+param['bias'],original[i],atol=3.e-5,rtol=1.e-4)
        for j in (0,1):
            pre,tail=x.template(q+run.SUFFIX[j])
            h=x.m.lm.model(inputs_embeds=torch.cat((pre,original[i],tail))[None],
                            use_cache=False).last_hidden_state[0,-1]
            yi=x.head@h
            values.append((yi[0]-yi[1])*(1-2*j))
        check.append(torch.stack(values))
    torch.testing.assert_close(margin,torch.stack(check),atol=5.e-5,rtol=1.e-4)
    student=torch.zeros(4,2,requires_grad=True)
    random=torch.randn_like(feat)
    loss=transfer((random,student),(feat,margin),4.,2.,.1)
    err=(random-feat)/torch.sqrt(1.+.25*feat.abs())
    across=torch.stack([(a-b).square().mean() for a in err for b in err]).mean()
    torch.testing.assert_close(loss[1],across)
    p=torch.sigmoid(margin/4.)
    kl=p*torch.log(2*p)+(1.-p)*torch.log(2*(1.-p))
    torch.testing.assert_close(loss[2],.1*kl.mean())
    loss.sum().backward()
    torch.testing.assert_close(student.grad,.1*(.5-p)/4./8.)
    test=audio[:4].clone().requires_grad_()
    obj=transfer(observe(x,test,param,qs),(feat,margin),4.,2.,.1)
    obj.sum().backward()
    assert test.grad.abs().sum()>0 and torch.isfinite(test.grad).all()
    comp=transfer((feat,margin),(feat,margin),4.,2.,.1)
    assert comp.abs().max()<1.e-6
    s=config()
    schedule=list(batches(range(32),48,s['seed']))
    for i in range(6):
        sub=schedule[i*8:i*8+8]
        assert sorted([j for batch in sub for j in batch])==list(range(32))
        assert all([j//8 for j in batch]==list(range(4)) for batch in sub)
    base=warm(x,audio,param,12)
    expected,_=prior(x,audio[None],param,dict(start='pool',steps=40,keep=[12],lr=.065))
    torch.testing.assert_close(base,expected[12][0])
    s.update(keep=[0,8],steps=8,warm=2)
    snapshot={k:v.clone() for k,v in x.m.lm.named_parameters()}
    generated,log=fit(x,audio,param,s)
    assert set(generated)=={0,8} and not torch.equal(generated[0],generated[8])
    assert all(v.shape==(4,64) for v in generated.values())
    assert len(log['steps'])==8 and len(log['teacher'])==32
    assert all(torch.equal(snapshot[k],v) for k,v in x.m.lm.named_parameters())
    print('Probe schedule, guarded warm start, frozen weights, response differences and gradients passed.')


if __name__=='__main__':main()

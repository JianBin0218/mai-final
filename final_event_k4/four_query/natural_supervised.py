"""Secondary matched experiment on the same 472 recordings with human label supervision."""
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
from worker import check_guard,load_model
from cohorts import write_scores,read
from sources import freeze,save
from full_width import FullWidthWriter
from four import no_reread
from natural_fit import CONFIG,PILOT,SEEDS,EPOCHS,MODELS,CACHE,order
from natural_train import Update,development,load_support,reader_for,evaluate
from natural_label import LABELLED,targets,folder,identity,select,verify


def loss(student,teacher,truth,weight,penalty):
    """Only the first column has a known answer. The second contributes via changes only."""
    assert student.shape==teacher.shape==(len(truth),2) and weight.shape==truth.shape
    ce = F.binary_cross_entropy_with_logits(student[:,0],truth,weight=weight)
    delta = ((student[:,0]-student[:,1]-teacher[:,0]+teacher[:,1])*.5).square().mean()
    total = ce+penalty*delta if penalty else ce
    return total,ce,delta


def step(net,train,support,labels,indices,layouts,penalty):
    reader,ids = train
    _,swap,values,masks,teacher,_ = support
    own = indices//4
    source = torch.from_numpy(np.stack((own,swap[own]),1).ravel())
    device = ids.device
    h = net(values.index_select(0,source).to(device).float(),masks.index_select(0,source).to(device))
    prompts = 2*ids[torch.as_tensor(indices,device=device)]+torch.as_tensor(layouts,device=device)
    logits = reader(h,prompts.repeat_interleave(2)).view(len(indices),2,2)
    sign = torch.as_tensor(1-2*layouts,device=device,dtype=logits.dtype)
    student = (logits[:,:,0]-logits[:,:,1])*sign[:,None]
    return loss(student,teacher[indices,layouts].to(device),
                labels[0][indices].to(device),labels[1][indices].to(device),penalty)


def fit(m,arm,seed,limit,train,support,dev,labels):
    d=folder(m,arm,seed,True)
    d.mkdir(parents=True,exist_ok=True)
    trace=d/"fit.json"
    config=identity(m,arm,seed)
    if trace.is_file():
        prev=read(trace)
        assert prev["identity"]==config
        if prev["completed"]>=limit:
            verify(m,arm,seed,limit)
            print(m,arm,seed,"verified fit",limit,flush=True)
            return
        print(m,arm,seed,"restart incomplete fit",flush=True)
    torch.manual_seed(seed)
    _,ids=train
    net=Update(FullWidthWriter.from_fixed(m,seed).params,support[-1]).to(ids.device)
    opt=torch.optim.AdamW([dict(params=[net.delta["gain"],net.delta["offset"]],lr=CONFIG["lr"]),
                           dict(params=[net.delta["key"]],lr=CONFIG["score_lr"])],
                          betas=(.9,CONFIG["beta2"]),weight_decay=CONFIG["decay"])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CONFIG["epochs"]*len(ids)//CONFIG["batch"],
                                                     eta_min=CONFIG["lr"]*CONFIG["end"])
    print(m,arm,seed,"start",limit,"epochs, penalty",config["penalty"],flush=True)
    history=[]
    start=time.perf_counter()
    for ep,order_idx,order_layout in order(seed):
        running=torch.zeros(4,device=ids.device)
        net.train()
        for j,(idx,layout) in enumerate(zip(order_idx,order_layout,strict=True)):
            opt.zero_grad(set_to_none=True)
            total,ce,delta=step(net,train,support,labels,idx,layout,config["penalty"])
            total.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),CONFIG["clip"],error_if_nonfinite=True)
            opt.step()
            sched.step()
            running+=torch.stack((total.detach(),ce.detach(),delta.detach(),norm))
            if (j==0 and ep==1) or (j+1)%100==0:
                print(m,arm,seed,"epoch",ep,"step",j+1,"loss",round(float(running[0])/(j+1),5),
                      "peak MiB",torch.cuda.max_memory_allocated()//2**20,
                      "elapsed",round(time.perf_counter()-start,1),flush=True)
            del total,ce,delta,norm
        row=dict(epoch=ep,steps=len(order_idx),objectives=(running/len(order_idx)).cpu().tolist())
        if ep in EPOCHS and (seed==PILOT or ep==limit):
            net.eval()
            tag=f"epoch{ep:02}"
            state={k:v.detach().cpu().numpy() for k,v in net.compiled().items()}
            proof=write_scores(d/(tag+".npz"),state,dict(identity=config,epoch=ep))
            row.update(checkpoint=proof["scores"],**evaluate(m,dev,d,tag))
        history.append(row)
        print(m,arm,seed,ep,row.get("development"),"seconds",round(time.perf_counter()-start,1),flush=True)
        save(trace,dict(identity=config,completed=ep,epochs=history,amplitude=support[-1],
                        torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                        seconds=round(time.perf_counter()-start,2),peak_MiB=torch.cuda.max_memory_allocated()//2**20))
        if ep==limit:
            break
    verify(m,arm,seed,limit)


def run(x,m,stage):
    support=load_support(m)
    labels=tuple(torch.from_numpy(v) for v in targets())
    assert len(labels[0])==4*len(support[0])
    dev=development(x,m)
    x.audio=x.prefix=no_reread
    train=reader_for(x,m,support[0])
    local=CACHE/m/"supervised"/"choice.json"
    if stage in ("pilot","all"):
        for arm in LABELLED:
            fit(m,arm,PILOT,CONFIG["epochs"],train,support,dev,labels)
        freeze(local,select(m))
        print(m,"labelled common epoch",read(local)["epoch"],flush=True)
    if stage in ("replicate","all"):
        choice=select(m)
        assert choice==read(local)
        for seed in SEEDS[1:]:
            for arm in LABELLED:
                fit(m,arm,seed,choice["epoch"],train,support,dev,labels)


if __name__=="__main__":
    check_guard()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=MODELS)
    p.add_argument("stage",choices=("pilot","replicate","all"))
    args=p.parse_args()
    run(load_model(args.model),args.model,args.stage)

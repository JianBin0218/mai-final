"""Independent tests of routing assignments, weighted draws, and held-out decisions."""
import itertools
from pathlib import Path
import sys
import numpy as np
from mix_design import (ROOT, SEEDS, GRID, MODELS, arm, order, assignment, verify, design,
                        read, sha, digest, get_scores, initial, choose, COUNT, OUT)
from mix_metrics import recount, labels, inverse_frequency
from mix_lock import check_sources, locked, results, params, manifest, packet_info, WORK, K
from mix_stats import Design, GROUP_SEED, FIT_SEED, INDEPENDENT, B, PAIRINGS
from mix_frontier import self_test, envelope
from mix_theory import verify as verify_theory
from mix_natural import rates
from measures import BITS


def schedules():
    assert design()==read(ROOT/"design.json")
    lock=verify()
    for s in SEEDS:
        layout=order("qwen",s).astype(int)
        assert np.array_equal(layout,order("dasheng",s))
        previous=set()
        for k in GRID:
            # Independent construction using explicit permutations, versions
            # and question-text swaps rather than XOR.
            rng=np.random.default_rng(2026122100+s)
            use={(i,int(j)) for i in range(7) for j in rng.permutation(48)[:3*k]}
            flips=rng.integers(0,2,(7,48))
            idx=assignment(s,k).astype(int)
            assert previous<=use
            previous=use
            assert len(use)*32==int(2*COUNT*k/16)
            calls={}
            for epoch,batches in enumerate(layout):
                for j,o in batches.reshape(-1,2):
                    clip,t=divmod(j,4)
                    version,group=divmod(clip//4,48)
                    u=t
                    if (version,group) in use:
                        u=([2,3,0,1] if flips[version,group]==epoch else [3,2,1,0])[t]
                    w=4*clip+u
                    assert idx[epoch,j]==w
                    calls[j,o]=calls.get((j,o),0)+1
            assert len(calls)==2*COUNT and set(calls.values())=={1}
    return lock


def resampling_test():
    """Reconstruct draws from explicit indices, independently of multiplicity code."""
    rng=np.random.default_rng(21)
    x=rng.integers(-2,3,(9,4,5))*.5
    y=rng.integers(-2,3,(9,4,5))*.5
    group=np.random.default_rng(GROUP_SEED).integers(0,9,(B,9))
    left=np.random.default_rng(FIT_SEED).integers(0,5,(B,5))
    right=np.random.default_rng(INDEPENDENT).integers(0,5,(B,5))
    names=np.array([[str((4*i+j)%8) for j in range(4)] for i in range(9)])
    for macro in (False,True):
        draw=Design(names,5,macro)
        value=draw.contrast(x,y)
        w=inverse_frequency(names) if macro else np.ones_like(names,dtype=float)
        if macro:
            partial=[(x-y)[names==name].mean() for name in sorted(set(names.ravel()))]
            assert np.isclose(value["mean"],100*np.mean(partial))
        def naive(z):
            mass=w[group].sum((1,2))
            return (z[group]*w[group][...,None]).sum((1,2))/mass[:,None]
        a,b=naive(x),naive(y)
        cases=[a-b,np.take_along_axis(a-b,left,1),
               np.take_along_axis(a,left,1)-np.take_along_axis(b,right,1)]
        for key,z in zip(PAIRINGS,cases,strict=True):
            quant=np.percentile(100*z.mean(1),[2.5,97.5])
            np.testing.assert_allclose(quant,value[key],atol=1.e-8,rtol=0)


def edge_cases():
    # Both earlier prompts give a constant answer, current cue always succeeds.
    bits=np.ones((3,6,4,4,4,2),bool)
    for t in range(4):
        bits[:,:,:,t,t,:]=BITS[:,t,None]
    def scores(v):
        z=v==np.array([True,False])
        return np.stack([z,~z],-1).astype(float)
    z=recount(scores(bits),"early")
    assert all((z[k]==v).all() for k,v in dict(M=1,P=0,D=1,gain_I=1,outside=1,S=0).items())
    z=recount(np.zeros_like(scores(bits)),"early")
    assert (z["M"]==0).all() and (z["P"]==0).all() and (z["single"]==.5).all()
    # The positive and negative files are paired in opposite directions in the two slots.
    for t in range(4):
        for w in range(4):
            bits[:,:,:,w,t,:]=BITS[:,w,None]
    z=recount(scores(bits),"early")
    assert (z["S"]==1).all() and (z["rate_I"]==0).all() and (z["outside"]==0).all()
    for t in range(4):
        bits[:,:,:,:,t,:]=BITS[:,t,None,None]
    z=recount(scores(bits),"early")
    assert (z["P"]==1).all() and (z["gain"]==0).all() and (z["D"]==0).all()
    for m in MODELS:
        for split in ("original","stress"):
            x,_=get_scores(OUT/f"{m}-{split}.npz")
            rates(manifest(split),x["equal"])


def scalar_check(m, values, report, names):
    """Directly address option scores, avoiding all shared grid/permutation code."""
    for role,v in values.items():
        totals=[]
        for g in range(len(v)):
            for t in range(4):
                rows=[]
                for f in range(6):
                    z=v[g,f]
                    per=[]
                    other=([2,3] if t<2 else [0,1])
                    for background,layout in itertools.product(other,(0,1)):
                        i,j=[h for h,bits in enumerate(BITS) if bits[background]]
                        if not BITS[i,t]:
                            i,j=j,i
                        assert BITS[i,t] and not BITS[j,t]
                        def reply(c,w):
                            if role=="fixed":
                                pair=z[c,t,layout]
                            elif role=="cued":
                                pair=z[c,t,w,layout]
                            else:
                                pair=z[c,([t]+other)[w],t,layout]
                            return bool(pair[0]>=pair[1])==(layout==0)
                        hit=[reply(i,w) and not reply(j,w) for w in range(3)]
                        e=sum(hit[1:])/2
                        invariant=all(reply(c,1)==reply(c,2) for c in (i,j))
                        per.append((int(hit[0]),e,(1-e)*invariant,(int(hit[0])-e)*invariant))
                    rows.append(np.mean(per,axis=0))
                totals.append(rows)
        by_pair=np.array(totals).reshape(len(v),4,6,4)
        six=by_pair.mean((0,1,2))*100
        terms=recount(v,role)
        keys=("M","P","D","gain_I")
        for i,k in enumerate(keys):
            assert np.array_equal(by_pair[:,:,:,i],terms[k])
            if role=="cued":
                assert abs(six[i]-report["cued"]["all"][k]["mean"])<1.e-8
            else:
                point=by_pair[:,:,1:,i].mean()*100
                assert abs(point-report["primary"]["levels"][role][k]["mean"])<1.e-8
                for label in set(names.ravel()):
                    macro=by_pair[:,:,1:,i][names==label].mean()*100
                    assert abs(macro-report["by_name"][role][label][k])<1.e-8
    print("scalar scoring independently verified",m,len(values),"arms",flush=True)


def files(m,split):
    """Optional local check of every serialized byte and archived logit tensor."""
    tags=read(packet_info(m,split))["files"]
    data=results(m,split,locked())
    root=WORK/m/split
    for tag,stamp in tags.items():
        role,seed=tag.split("-")
        p=root/"files"/(tag+".bin")
        assert p.stat().st_size==stamp["size"] and sha(p)==stamp["sha"]
        a,meta=get_scores(root/"read"/(tag+".npz"))
        assert meta["input"]["sha"]==stamp["sha"]
        f=SEEDS.index(int(seed))
        subset=data[role][:,f]
        assert np.array_equal(a["logits"],subset.reshape(a["logits"].shape))
    print("all addressed files and reader scores",m,split,len(tags),flush=True)


def full():
    report=read(ROOT/"results.json")
    names=labels(read(ROOT/"parents.json")["groups"])
    for m in MODELS:
        a=results(m,"new",locked())
        scalar_check(m,a,report["models"][m],names)
        row=report["models"][m]["choice"]
        candidates=sorted(row["grid"],key=lambda x:(-x["P"],-x["M"],x["k"]))
        best=next(r for r in candidates if r["M"]+5>=row["grid"][0]["M"])
        assert best["k"]==row["selected"]
        assert envelope(row["grid"])==report["models"][m]["primary"]["frontier"]["development"]


if __name__=="__main__":
    schedules()
    print("cohort",check_sources(),flush=True)
    assert verify_theory()==read(ROOT/"theory.json")
    self_test()
    resampling_test()
    edge_cases()
    if "--complete" in sys.argv:
        full()
    if "--files" in sys.argv:
        for m in MODELS:
            for split in ("new","original","stress"):
                files(m,split)
    print("allocation, assignments, trial extraction, intervals, dual bound and identification verified")

"""An answer oracle over two earlier cues, and a separate natural-question grid.

In the controlled case the two targets are one stem on two recordings. In
the natural grid they are distinct, opposite-answer stems on one recording.
"""
import sys
import numpy as np


def oracle_terms(current,earlier,hit1,hit2,invariant):
    """Upper bound on any per-read choice between two earlier decisions.

    The penultimate axis of each hit tensor is earlier cue, not target.
    The two maxima may choose *different* earlier cues.
    """
    assert hit1.shape==hit2.shape and hit1.shape[:-2]+hit1.shape[-1:]==earlier.shape
    assert hit1.shape[-2]==2 and hit1.dtype==hit2.dtype==bool
    assert np.array_equal(earlier,(hit1&hit2).mean(-2))
    oracle=(hit1.any(-2)&hit2.any(-2)).astype(float)
    assert np.all(oracle>=earlier) and np.array_equal(oracle[invariant],earlier[invariant])
    return dict(oracle=oracle,vs_oracle=current-oracle,oracle_minus_P=oracle-earlier,
                won_oracle=current*(1.-oracle),lost_oracle=(1.-current)*oracle)


def natural(rows,z):
    """Group by recording and fit, averaging over all four target pairs and two layouts."""
    from review_human import score
    n,f=z.shape[:2]
    assert z.shape==(len(rows),f,4,4,2,2)
    truth=np.array([r["bits"] for r in rows],dtype=bool)
    assert (truth.sum(1)==2).all()
    yes=z.argmax(-1)==np.array([0,1])
    # Canonical question order [positive0, positive1, negative0, negative1].
    initial=np.argsort(~truth,axis=1,kind="stable")
    a=np.take_along_axis(yes,initial[:,None,:,None,None],axis=2)
    a=np.take_along_axis(a,initial[:,None,None,:,None],axis=3)
    assert a.shape==(n,f,4,4,2)
    values={}
    def save(k,v):
        assert v.shape==(n,f,2)
        values.setdefault(k,[]).append(v.astype(float))
    for p in (0,1):
        for neg in (2,3):
            cue=[p^1,neg^1]
            left=a[:,:,cue,p]
            right=a[:,:,cue,neg]
            agrees=(left==np.array([True,False])[:,None])&(right==left)
            opposes=(left!=np.array([True,False])[:,None])&(right==left)
            F=agrees.all(2)
            R=opposes.all(2)
            current=(a[:,:,p,p]&~a[:,:,neg,neg]).astype(float)
            earlier=(left&~right).mean(2)
            gain=current-earlier
            ext=F|R
            invariant=(left[:,:,0]==left[:,:,1])&(right[:,:,0]==right[:,:,1])
            assert not np.any(ext&invariant)
            save("M",current)
            save("P",earlier)
            save("gain",gain)
            save("F",F)
            save("R",R)
            save("S",F.astype(float)-R)
            save("outside",gain*~ext)
            for k,mask in {"E":ext,"B":~ext&~invariant,"I":invariant}.items():
                save("rate_"+k,mask)
                save("gain_"+k,gain*mask)
                save("won_"+k,current*(1.-earlier)*mask)
                save("lost_"+k,(1.-current)*earlier*mask)
            for k,v in oracle_terms(current,earlier,left,~right,invariant).items():
                save(k,v)
    result={k:np.stack(v,-1).mean((2,3)) for k,v in values.items()}
    prior=score(rows,"matched",z)
    for k in ("M","P"):
        assert np.array_equal(prior[k],result[k])
    assert np.array_equal(result["gain"],result["gain_E"]+result["outside"])
    assert np.array_equal(result["outside"],result["gain_B"]+result["gain_I"])
    assert np.array_equal(result["gain"],result["vs_oracle"]+result["oracle_minus_P"])
    assert np.array_equal(result["vs_oracle"],result["won_oracle"]-result["lost_oracle"])
    return result


def report(complete):
    from review_human import Draw,earlier,sample,exchange_groups,MODELS,DRAWS
    from budget_design import PROTOCOL,HERE,sha
    if complete:
        from review_lock import verify,read_output
        verify("natural")
    rows,swap=sample("original")
    groups=exchange_groups(rows,swap)
    out=dict(design=sha(HERE/"review_scope.md"),protocol=PROTOCOL,draws=DRAWS,models={})
    for m in MODELS:
        versions={"six":earlier(m)["matched"]}
        if complete:
            new,_=read_output(m,"original")
            versions.update(ten=new["matched"],equal=new["equal"],selected=new["selected"])
        out["models"][m]={}
        for method,z in versions.items():
            v=natural(rows,z)
            sampler=Draw(groups,z.shape[1],np.ones(len(rows)))
            estimates={k:sampler.result(sampler.boot(x,"matched")) for k,x in v.items()}
            out["models"][m][method]=estimates
            print(m,method,*[f"{k} {estimates[k]['mean']:.3f}" for k in
                ("M","P","S","gain","gain_I","oracle","vs_oracle")])
    return out


if __name__=="__main__":
    from budget_design import OUT,freeze
    assert __debug__ and sys.argv[1:] in ([],["complete"])
    full=len(sys.argv)>1
    result=report(full)
    if full:
        freeze(OUT/"natural_cues.json",result)

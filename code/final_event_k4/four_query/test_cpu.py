"""Numerical tests for directional scoring, ties, paired resampling and label separation."""
import numpy as np
from rates import analyze, columns, orientation_loss, pair_changes, B, FIT_SEED, GROUP_SEED
from integrity import OUT, screen_sources, check_logits, direct_count
from measures import BITS


def toy():
    rng = np.random.default_rng(61)
    g,n = 17,6
    data = dict(matched=rng.integers(-3,4,size=(g,n,4,4,4,2,2)),
                intervention=rng.integers(-2,3,size=(g,n,4,4,5,2,2)),
                fixed=rng.integers(-1,2,size=(g,n,4,4,2,2)),original=np.zeros((g,1,4,4,2,2)))
    toy = check_logits(data)
    assert (toy["original"]["P"]==0).all() and (toy["original"]["single"]==.5).all()
    result = analyze(data)["all"]
    v = columns(toy)
    groups = np.random.default_rng(GROUP_SEED).integers(g,size=(B,g))
    seeds = np.random.default_rng(FIT_SEED).integers(n,size=(B,n))
    for k in ("P","delta_M","delta_P","vs_original","cue_vs_earlier","single"):
        x = v[k][groups].mean((1,2))*100.
        y = v[k][groups[:,:,None],seeds[:,None,:]].mean((1,2))*100.
        assert np.allclose(np.percentile(x,[2.5,97.5]),result["source"][k][1:])
        assert np.allclose(np.percentile(y,[2.5,97.5]),result["crossed"][k][1:])
    # Flipping the selected development recipe never flips the meaning of either contrast.
    data.update(repeat=data["intervention"][:,:,:,:,3],alternate=data["intervention"][:,:,:,:,4])
    v = check_logits(data)
    a = columns(v,"varied")
    b = columns(dict(v,fixed=v["alternate"],alternate=v["fixed"]),"wider")
    for key in ("wider","varied","coverage","duration"):
        assert np.array_equal(a[key],b[key])
    assert np.array_equal(a["duration"]+a["coverage"],a["vs_repeat"])
    from rates import macro
    classes = [[dict(target=f"c{(i+j)%8}") for j in range(4)] for i in range(g)]
    # Four changes of the name-to-file assignment for each quartet, independently maxed.
    reference = data["matched"][:,:,:,np.arange(4),np.arange(4)]
    v = data["fixed"]
    counts = orientation_loss(reference,v)
    changes = []
    for j in (0,1,2,3):
        idx = np.arange(4)^j
        loss = direct_count(reference[:,:,idx])[0]-direct_count(v[:,:,idx])[0]
        changes.append(loss.sum(axis=1))
    assert counts["worst"]==int(np.max(changes,axis=0).sum()*16)
    change = pair_changes(data)
    for key,measure in [("original","M"),("redirected","P")]:
        row = change[key]
        assert row["total"]==16*g*n*(1 if measure=="M" else 2)
        assert row["lost_range"][0]<=row["lost"]<=row["lost_range"][1]
        assert np.isclose((row["gained"]-row["lost"])/row["total"],toy["fixed"]["P"].mean()-toy["matched"][measure].mean())
    transfer_design(toy)
    report = macro(data,classes)
    assert len(report["P"]["by_label"])==8
    return g


def transfer_design(results):
    """Check the held-name contrasts and the strict endpoints without using real scores."""
    from transfer_replay import contrasts,mechanism,CONTRASTS
    from rates import decision
    scores = dict(results)
    for name,source in zip(("frame","keys","values","in_span","outside"),
                           ("current","earlier","neutral","fixed","no_content")):
        scores[name] = results[source]
    data = contrasts(scores)
    assert np.array_equal(data["values_minus_keys"],results["neutral"]["P"]-results["earlier"]["P"])
    assert np.array_equal(data["outside_only"],results["no_content"]["P"]-results["current"]["P"])
    intervals = {k:[2,1,3] for k in CONTRASTS}
    assert mechanism(intervals)
    for k in CONTRASTS:
        assert not mechanism(dict(intervals,**{k:[2,0,3]}))
    good = dict(delta_M=[1,-5,7],delta_P=[2,.01,4],single=[60,50.01,70])
    assert decision(good)
    for k,t in (("delta_M",-5.001),("delta_P",0),("single",50)):
        assert not decision(dict(good,**{k:[0,t,100]}))


def query_identity():
    """The common prior cancels, including when two different scorers induce identical weights."""
    rng = np.random.default_rng(20261216)
    for t,r in ((256,256),(51,1056),(8,3)):
        z = rng.normal(size=(t,r))
        prior = np.zeros((4,t))
        for j in range(4):
            prior[j,j*t//4:(j+1)*t//4] = 4.
        c = rng.normal(size=(2,4,r))/np.sqrt(r)
        # One constant feature permits different scorers with identical softmax weights.
        z[:,-1] = 1.
        c[1,0,:-1] = c[0,0,:-1]
        v = c @ z.T + prior
        v = v-v.max(axis=-1,keepdims=True)
        a,b = np.exp(v)/np.exp(v).sum(axis=-1,keepdims=True)
        delta = ((a-b)*(np.log(a)-np.log(b))).sum(axis=-1)
        dual = ((c[0]-c[1])*(a@z-b@z)).sum(axis=-1)
        np.testing.assert_allclose(delta,dual,atol=1.e-13,rtol=1.e-13)
        assert abs(delta[0])<=1.e-13 and np.all(delta[1:]>0.)
        assert not np.array_equal(c[0,0],c[1,0])
        np.testing.assert_allclose(a[0],b[0],atol=1.e-15,rtol=1.e-13)


def projected_keys():
    """Changing an unrepresented coordinate can alter the four means without moving attention."""
    rng = np.random.default_rng(165)
    t,d,r = 17,12,5
    x,mu = rng.normal(size=(t,d)),rng.normal(size=d)
    basis = np.linalg.qr(rng.normal(size=(d,r)))[0]
    other = rng.normal(size=(t,d))
    other -= (other @ basis) @ basis.T
    sigma = rng.uniform(.7,1.8,size=r)
    c = rng.normal(size=(4,r))
    weight = (c/sigma) @ basis.T
    bonus = np.zeros((4,t))
    for j in range(4):
        bonus[j,j*t//4:(j+1)*t//4] = 4
    def softmax(s):
        w = np.exp(s+bonus-(s+bonus).max(axis=1,keepdims=True))
        return w/w.sum(axis=1,keepdims=True)
    def project(seq):
        return ((seq-mu) @ basis)/sigma
    a = softmax(c @ project(x).T)
    np.testing.assert_allclose(a,softmax(weight @ x.T),atol=1.e-13,rtol=0)
    np.testing.assert_allclose(a,softmax(weight @ (x+other).T),atol=1.e-13,rtol=0)
    np.testing.assert_allclose(project(x+other),project(x),atol=1.e-13,rtol=0)
    assert np.linalg.norm(a @ x-a @ (x+other))>1.e-3
    # When values lie entirely in the represented subspace, both means agree.
    y = (project(x)*sigma) @ basis.T + mu
    np.testing.assert_allclose(a @ y,(a @ project(x)*sigma) @ basis.T + mu,atol=1.e-13,rtol=0)
    # Simulate rounding inside the retained subspace. The two restorations are orthogonal.
    q4 = (a @ np.round(project(x)*sigma,1)) @ basis.T + mu
    inside = a @ y-q4
    outside = a @ x-a @ y
    np.testing.assert_allclose((inside*outside).sum(1),0,atol=1.e-13)
    np.testing.assert_allclose(inside+outside,a @ x-q4,atol=1.e-13)


def merge_test():
    """Compare each bipartite round against direct enumeration, including odd lengths and ties."""
    from merging import merge,step,WINDOW
    rng = np.random.default_rng(407)
    for n in (5,7,10,51,256):
        z = rng.normal(size=(n,11))
        for key,window in (("local",WINDOW),("global",n)):
            v = z
            while len(v)>4:
                options = []
                groups = {j:[v[j]] for j in range(1,len(v),2)}
                for i in range(0,len(v),2):
                    matches = []
                    for j in groups:
                        if abs(i//2-j//2)<=window:
                            cosine = (v[i] @ v[j])/(np.linalg.norm(v[i])*np.linalg.norm(v[j]))
                            matches.append((-cosine,i,j))
                    options.append(min(matches))
                for k,(_,i,j) in enumerate(sorted(options)):
                    if k<len(v)-4:
                        groups[j].append(v[i])
                    else:
                        groups[i] = [v[i]]
                y = np.stack([np.mean(groups[j],axis=0) for j in sorted(groups)])
                np.testing.assert_allclose(step(v,4,window),y,atol=1.e-12,rtol=0)
                v = y
            np.testing.assert_allclose(merge(z,key),v,atol=1.e-12,rtol=0)
        for kind in ("local","mean","global"):
            np.testing.assert_allclose(merge(np.ones_like(z),kind),1.)
    # Ties choose the earlier source and earliest eligible destination.
    np.testing.assert_allclose(step(np.arange(1.,6.)[:,None]).ravel(),[1.5,3,4,5])


def shortcut():
    # A writer transmits the original answer perfectly. A second writer keeps the whole event set.
    v = np.zeros((1,6,4,4,4,2,2))
    for i in range(4):
        for j in range(4):
            for order in (0,1):
                choice = order if BITS[i,j] else 1-order
                v[:,:,i,j,:,order,choice] = 1.
    fixed = np.stack([v[:,:,:,i,i] for i in range(4)],axis=3)
    data = dict(matched=v,fixed=fixed)
    rates = check_logits(data)
    assert np.all(rates["matched"]["M"]==1.) and np.all(rates["matched"]["P"]==0.)
    assert np.all(rates["matched"]["single"]==.5)
    table = pair_changes(data)
    assert table["original"]["kept"]==96 and table["redirected"]["gained"]==192
    assert np.all(rates["fixed"]["P"]==1.) and np.all(rates["fixed"]["M"]==1.)


if __name__=="__main__":
    assert __debug__
    shortcut()
    merge_test()
    query_identity()
    projected_keys()
    g = toy()
    plan = screen_sources(OUT/"parents.json")
    print("Local and global merging, pooling and projection identities, agreement shortcut, ties, independent enumeration and direct two-way resampling passed",
          g,"simulated groups,",B,"draws and",len(plan),"proposed quartets")

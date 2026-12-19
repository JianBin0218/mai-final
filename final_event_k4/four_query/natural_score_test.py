"""Artificial responses with known effects. No held-out data or model is loaded."""
import json
import numpy as np
from natural_dev import shifted
from natural_metrics import (BOOT, FIXED, METHODS, SWAPPED, SEEDS, analyse, decision,
                             exchange_indices, margin)


def artificial():
    rows = [dict(key=f"fake{i:03}",bits=[1,0,0,1] if i%2==0 else [0,1,1,0],
                 fsd_author=i>=49,older_author=False) for i in range(100)]
    pairs = {r["key"]:rows[i^1]["key"] for i,r in enumerate(rows)}
    swap = exchange_indices(rows,pairs)
    yes = np.array([r["bits"] for r in rows],dtype=np.float32)
    truth = 2*yes-1
    layout = np.array([[.5,-.5],[-.5,.5]],dtype=np.float32)
    def render(v,n):
        return np.repeat(v[:,None,:,None,None]*layout[None,None,None],n,axis=1)
    values = {}
    for arm in METHODS:
        n = 1 if arm in FIXED else len(SEEDS)
        for p in (("","swap_") if arm in SWAPPED else ("",)):
            y = truth if not p else truth[swap]
            if arm=="native":
                g = y
            elif arm=="direct":
                g = .75*y
            elif arm=="difference":
                # Reproduce the entire recording-dependent change, yet answer yes to everything.
                g = y+3
            else:
                g = np.zeros_like(y)
            values[p+arm] = render(g,n)
            assert np.array_equal(margin(values[p+arm])[:,0,:,0],g)
    values["matched"] = np.zeros((100,len(SEEDS),4,4,2,2),dtype=np.float32)
    return rows,pairs,values


def test():
    rows,pairs,logits = artificial()
    settings = dict(wide=.5,native=-.25,quarter=0.)
    for delta in (-2.,-.5,.25,1.):
        x = logits["direct"]
        assert np.array_equal(margin(shifted(x,delta)),margin(x)+delta)
    estimate = analyse(rows,pairs,logits,settings,"direct",dict(BOOT,n=301))
    assert json.loads(json.dumps(estimate))==estimate
    assert [v["recordings"] for v in estimate["evaluation"].values()]==[100,49,48]
    assert [v["clusters"] for v in estimate["evaluation"].values()]==[50,25,24]
    for name,part in estimate["evaluation"].items():
        assert part["summary"]["direct"]["redirect_pair"]["mean"]==100
        assert part["summary"]["direct"]["match"]["mean"]==100
        assert part["summary"]["swap_direct"]["redirect_pair"]["mean"]==0
        assert part["summary"]["difference"]["redirect_pair"]["mean"]==0
        assert part["summary"]["wide"]["redirect_pair"]["mean"]==0
        assert part["summary"]["matched"]["redirect"]["mean"]==50
        assert part["summary"]["native"]["redirect_pair"]["mean"]==100
    err = estimate["margin_error"]
    assert np.isclose(err["difference"]["difference"]["mean"],0)
    assert np.isclose(err["difference"]["common"]["mean"],9.)
    assert np.isclose(err["direct"]["difference"]["mean"],1/16)
    assert np.isclose(err["direct"]["common"]["mean"],0)
    assert np.isclose(err["text"]["difference"]["mean"],1.)
    both = {"qwen":estimate,"dasheng":estimate}
    result = decision(both,"direct")
    assert all(result[k] for k in ("task","gain","simple_controls","within_five_of_raw"))
    assert result["weighting_reduces_error"] and not result["weighting_helps_accuracy"]

    # A gain cannot pass the strict lower-bound criterion on identical predictions.
    for p in ("","swap_"):
        for name in ("difference","wide"):
            logits[p+name] = logits[p+"direct"].copy()
    equal = analyse(rows,pairs,logits,settings,"direct",dict(BOOT,n=299))
    check = decision({"qwen":equal,"dasheng":equal},"direct")
    assert check["task"] and not check["gain"] and not check["simple_controls"]
    assert not check["weighting_reduces_error"] and not check["weighting_helps_accuracy"]
    # A failure on either reader must break the joint claim.
    assert not decision({"qwen":estimate,"dasheng":equal},"direct")["gain"]


if __name__=="__main__":
    assert __debug__
    test()
    print("Verified the strict gates, ties, exchange sign, sensitivity subsets and error decomposition.")

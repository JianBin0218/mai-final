"""Group-level scores. No model weights, acoustic files, or fitting are used."""
import numpy as np
from worker import A
from measures import pred, ties, behavioral, BITS, avg, cross
from pairing import SEEDS, ORIGINAL

DETERMINISTIC={'direct','bf_direct','q8_direct','pool4','full','legacy_acoustic'}
PREVIOUS={'original','split'}
FIELDS=('match','match_pair','redirect','redirect_pair','both_correct')
EXTRA=('S','F','R','yes','same_letter','tied','agree_rewrite')


def independent(z):
    """Read logits depend on the current question alone. Insert the writing axis."""
    assert z.ndim==5 and z.shape[1]==z.shape[2] and z.shape[-2:]==(2,2)
    return np.broadcast_to(z[:,:,None],(*z.shape[:2],z.shape[2],*z.shape[2:]))


def stacked(rows,k):
    return np.stack([r[k] for r in rows],0).astype(np.float32)


def arms(enc,dec):
    # All arms have axes [seed, recording, initial question, target question, layout, logit].
    n=len(enc)
    assert len(dec)==n and n in (3,4)
    idx=np.arange(n)
    out={}
    for k in ('original','matched','balanced','blind'):
        v=stacked(enc,k).swapaxes(0,1)
        out[k]=np.broadcast_to(v,(len(v),n,n,n,2,2)) if k=='blind' else v
    out['full']=independent(stacked(enc,'full')[None])
    out['rewrite']=independent(out['matched'][:,:,idx,idx])
    out['q4_early']=stacked(dec,'cross').swapaxes(0,1)
    out['rebind']=independent(out['q4_early'][:,:,idx,idx])
    for col,name in (('q4_direct','direct'),('pool4','pool4'),('legacy','legacy_acoustic'),
                     ('bf_direct','bf_direct'),('q8_direct','q8_direct')):
        out[name]=independent(stacked(dec,col)[None])
    for k in ('bf_rebind','q8_rebind'):
        out[k]=independent(stacked(dec,k).swapaxes(0,1))
    # Previous split format retained an original text string and a signed BF16 scalar.
    # Zero goes to "no", matching read_branch in split_store/codec.py.
    same=np.where(stacked(dec,'header').swapaxes(0,1)>0,1.,-1.)
    assert same.shape==(len(ORIGINAL),n,n)
    out['split']=np.broadcast_to(out['legacy_acoustic'],out['original'].shape).copy()
    out['split'][:,:,idx,idx]=same[...,None,None]*np.array([[1,-1],[-1,1]])
    for k,v in out.items():
        s=1 if k in DETERMINISTIC else len(ORIGINAL if k in PREVIOUS else SEEDS)
        assert v.shape==(s,n,n,n,2,2) and np.isfinite(v).all(),(k,v.shape)
    return out


def triads(v,reference):
    p=pred(v)
    assert p.shape[1:]==(3,3,3,2)
    # For target i, use positive file i and negative file j. Both write with
    # target i for repeats, or absent event k for redirects.
    i,j=np.where(~np.eye(3,dtype=bool))
    k=3-i-j
    def pairs(a,w):
        return np.stack((a[:,i,w,i],a[:,j,w,i]),-1)
    truth=np.array([True,False])
    own=pairs(p,i)==truth
    new=pairs(p,k)
    ok=new==truth
    # On file i with initial k, both current questions i and j are read from that one record.
    both=p[:,i,k,i]&~p[:,i,k,j]
    ref=pairs(pred(reference),i)
    return dict(match=avg(own),match_pair=avg(own.all(-1)),
                redirect=avg(ok),redirect_pair=avg(ok.all(-1)),both_correct=avg(both),
                yes=avg(new),same_letter=avg(new[:,:,0]!=new[:,:,1]),
                tied=avg(pairs(ties(v),k)),agree_rewrite=avg(new==ref))


def summarize(v,reference):
    if v.shape[1]==3:
        return triads(v,reference)
    summary=behavioral(v)
    summary['tied']=avg(cross(ties(v)))
    summary['agree_rewrite']=avg(cross(pred(v))==cross(pred(reference)))
    return {k:summary[k] for k in FIELDS+EXTRA}


def scores(enc,dec):
    out=arms(enc,dec)
    i=np.arange(len(enc))
    legacy=independent(out['original'][:,:,i,i])
    result={k:summarize(v,legacy if k in PREVIOUS else out['rewrite']) for k,v in out.items()}
    for k in ('rebind','rewrite','direct','bf_rebind','bf_direct','q8_rebind','q8_direct','full','blind','pool4','legacy_acoustic'):
        stats=result[k]
        assert np.allclose(stats['match'],stats['redirect'])
        assert np.allclose(stats['match_pair'],stats['redirect_pair'])
        if 'S' in stats:assert (stats['S']==0).all()
    for k,baseline in (('rebind','q4_early'),('rewrite','matched')):
        assert np.array_equal(result[k]['match_pair'],result[baseline]['match_pair'])
    assert np.allclose(result['split']['redirect_pair'],result['legacy_acoustic']['redirect_pair'])
    return result


def check_inputs(clips,timing):
    n=3 if timing=='raw' else 4
    assert len(clips)==n and all(c['timing']==timing for c in clips)
    assert all(len(c['stems'])==n and c['stems']==clips[0]['stems'] for c in clips)
    assert len(set(clips[0]['stems']))==n
    assert np.array_equal([c['bits'] for c in clips],BITS if n==4 else np.eye(3,dtype=int))


def spotcheck(d):
    """Diagnostic reproducibility for different batching, with no change to the scored logits."""
    def cmp(a,b):
        a=np.array(a)
        b=np.array(b)
        assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
        return dict(mismatch=int((pred(a)!=pred(b)).sum()),total=pred(a).size,
                    max_logit_difference=float(np.abs(a-b).max()))
    mixed=np.array(d['cross'])
    ids=np.arange(mixed.shape[1])
    return dict(isolated_rebind=cmp(mixed[0,0,0],d['single']),
                isolated_direct=cmp(d['q4_direct'][0],d['single_direct']),
                diagonal=cmp(mixed[:,ids,ids],d['same_batch']))

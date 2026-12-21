"""Canonical estimands. The leading axes are seed, mixture, and writing question.

Within one quartet clips are ordered (0,2), (0,3), (1,2), (1,3). To make
uncertainty honest we retain only the seed axis and never pool across quartets
here. No model or trained weights are needed.
"""
import numpy as np

BITS=np.array([[1,0,1,0],[1,0,0,1],[0,1,1,0],[0,1,0,1]],dtype=bool)
W=np.arange(4)
OTHER=np.array([[2,3],[2,3],[0,1],[0,1]])
ALTERNATE=W^1
CHANGE_W=np.arange(4)[:,None]^np.array([2,2,1,1])
CHANGE_T=np.arange(4)[:,None]^np.array([1,1,2,2])
EXPECTED=BITS[None,:,:,None,None]
TARGET=BITS[:,OTHER][None,:,:,:,None]

def avg(z):
    return z.astype(np.float64).reshape(len(z),-1).mean(axis=1)

def pred(logits):
    assert logits.shape[-2:]==(2,2)
    return (logits[...,1]>logits[...,0])==np.array([0,1])

def ties(logits):
    return logits[...,1]==logits[...,0]

def margin(logits):
    return ((logits[...,0,0]-logits[...,0,1])+(logits[...,1,1]-logits[...,1,0]))/2.

def cross(z):
    return z[:,:,W[:,None],OTHER]

def code(q):
    return avg(q==EXPECTED)*2-1

def orientation(q):
    # event F, event R. Both directions require four separate decisions.
    assert q.shape[1:]==(4,4,2,2)
    def all_four(a):
        return a.reshape(len(a),4,2,2,2,2).all(axis=(3,4))
    return all_four(q==EXPECTED),all_four(q!=EXPECTED)

def signed(q):
    forward,reverse=orientation(q)
    return avg(forward)-avg(reverse)

def behavioral(core):
    assert core.shape[1:]==(4,4,4,2,2)
    native=pred(core)
    own=native[:,:,W,W]
    q=cross(native)
    f,r=orientation(q)
    valid=(~cross(ties(core))).reshape(len(core),4,2,2,2,2).all(axis=(3,4))
    g=q.copy()
    g[:,:,:,1]=q[:,:,:,1,::-1]
    own_ok=own==BITS[None,:,:,None]
    q_ok=q==TARGET
    w_twin=own_ok[:,CHANGE_W,W]
    t_twin=q_ok[:,CHANGE_T,W]
    return dict(F=avg(f),R=avg(r),S=avg(f)-avg(r),alignment=code(q),
        strict=avg(f.all(-1))-avg(r.all(-1)),other_layout=signed(g),
        nontied=avg(f&valid)-avg(r&valid),
        match=avg(own_ok),match_pair=avg(own_ok&w_twin),
        redirect=avg(q_ok),redirect_pair=avg(q_ok&t_twin),
        both_correct=avg(q_ok.all(axis=3)),identical=avg(q[:,:,:,0]==q[:,:,:,1]),
        yes=avg(q),same_letter=avg(q[...,0]!=q[...,1]),
        rank=ranking(cross(core)))

def ranking(x):
    m=margin(x)
    a=np.sign(m[...,0]-m[...,1])
    present=np.where(TARGET[...,0,0],1.,-1.)
    return .5+.5*avg(a*present)

def components(x):
    m=margin(x)
    return (m[...,0]+m[...,1])/2.,(m[...,0]-m[...,1])/2.

def coordinate(z):
    assert z.shape[1:]==(4,4)
    diff=(z-z[:,:,ALTERNATE])*np.where(BITS,1.,-1.)[None]
    delta=(z-z[:,CHANGE_W,W])*np.where(BITS,1.,-1.)[None]
    same_slot=avg(np.sign(diff))
    return dict(coord_gap=avg(diff),coord_rank=.5+.5*same_slot,
        fixed_noun_rank=.5+.5*avg(np.sign(delta)))

def intervention(base,edit,sham):
    assert base.shape==edit.shape==sham.shape and base.shape[1:]==(4,4,2,2,2)
    b,e,u=map(pred,(base,edit,sham))
    w,after,control=map(code,(b,e,u))
    out=dict(after=after,after_sham=control,P=(w-after)/2,H=(w+after)/2,
             adjusted=(control-after)/2,interaction=2*(avg(b)-avg(e)))
    assert np.allclose(out['P']+out['H'],w,atol=1e-12)
    out['P_minus_H']=out['P']-out['H']
    def transition(x,positive):
        right=(b==EXPECTED) if positive else (b!=EXPECTED)
        return (right&(x!=b)).all(axis=3)
    for name,x in [('edit',e),('sham',u)]:
        out[name+'_joint']=avg(transition(x,True))
        out[name+'_inverse']=avg(transition(x,False))
        out[name+'_strict']=avg(transition(x,True).all(-1))
        out[name+'_flip']=avg(b!=x)
        out[name+'_accuracy']=avg(x==TARGET)
    for k in ('joint','inverse','strict','flip'):
        out['gain_'+k]=out['edit_'+k]-out['sham_'+k]
    out['signed_gain']=out['gain_joint']-out['gain_inverse']
    c,d=components(base)
    for name,x in [('edit',edit),('sham',sham)]:
        p,q=components(x)
        out[name+'_common']=avg(abs(p-c))
        out[name+'_contrast']=avg(abs(q-d))
        out[name+'_rank']=ranking(x)
    out['common_minus_contrast']=out['edit_common']-out['edit_contrast']
    return out

def full_audio(full):
    assert full.shape==(4,4,4,2,2)
    native=np.repeat(full[None,:,0,None],4,axis=2)
    out=behavioral(native)
    assert np.allclose(out['alignment'],0.) and not out['S'].any()
    for f,task in enumerate(('canonical','present','absent','direct')):
        out[task]=avg(pred(full[None,:,f])==(BITS[None,:,:,None]^(f==2)))
    assert np.allclose(out['canonical'],out['redirect'])
    return out

def assigned(f):
    base,ed=f['core'],f['bridge']
    assert ed.shape[1:]==(4,4,2,2,2,2)
    return {**behavioral(base),**coordinate(f['coordinate']),
            **intervention(cross(base),ed[:,:,:,0],ed[:,:,:,1]),'step':avg(abs(f['shift']))}

def original(f):
    core=f['core']
    assert core.shape[1:]==(4,4,3,4,2,2)
    x,e,u=[core[:,:,:,a] for a in range(3)]
    z=f['coord'][:,:,0]
    out={**behavioral(x),**coordinate(z),**intervention(cross(x),cross(e),cross(u)),
         'step':avg(abs(f['shift'])),'axis_accuracy':avg((z>0)==BITS[None])}
    assert f['read'].shape[1:]==(4,4,3,3,2,2,2)
    for j,name in enumerate(('present','absent','direct')):
        base,edit,sham=[pred(f['read'][:,:,:,a,j]) for a in range(3)]
        out[name+'_accuracy']=avg(base==(TARGET^(j==1)))
        out[name+'_read']=avg(edit!=EXPECTED)-avg(sham!=EXPECTED)
        out[name+'_flip']=avg(edit!=base)-avg(sham!=base)
        out[name+'_S']=signed(base)
        if j==2: continue
        v=f['coord'][:,:,j+1]
        ok=(v>0)==BITS[None]
        out[name+'_presence']=avg(ok)
        out[name+'_truth']=avg(ok if j==0 else ~ok)
        out[name+'_rank']=coordinate(v)['fixed_noun_rank']
        y=cross(pred(f['write'][:,:,j]))
        out[name+'_written_S']=signed(y)
        out[name+'_written_W']=code(y)
        out[name+'_written_redirect']=avg(y==TARGET)
    out['write_sign_change']=avg((f['coord'][:,:,1]>0)!=(f['coord'][:,:,2]>0))
    assert f['ridge'].shape[1:]==(4,4,4,2)
    linear=f['ridge']>0
    for j,key in enumerate(('intact','edit','sham','center')):
        ok=linear[:,:,:,j]==TARGET[...,0]
        out['ridge_'+key]=avg(ok)
        out['ridge_both_'+key]=avg(ok.all(axis=-1))
    out['ridge_flip']=avg(linear[:,:,:,0]!=linear[:,:,:,1])
    out['native_minus_ridge_flips']=out['edit_flip']-out['ridge_flip']
    out['center_minus_native']=out['ridge_center']-out['redirect']
    return out


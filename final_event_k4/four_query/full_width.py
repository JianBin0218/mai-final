"""Fold the learned scorers back onto the encoder output. No fitting or question at ingestion.

This is a follow-up to the four-bit experiment. Using the original values and removing the
quantizer changes the writer, even though compilation of the *linear* score is exact.
"""
from pathlib import Path
import sys
import torch
from fixed import T, D, R

HERE = Path(__file__).resolve().parent


def compile_width(m,bank,weights):
    """Create three 4 x D matrices. The omitted constant from centering cancels in the softmax."""
    r,d = R[m],D[m]
    sig = bank["rms"][:r]
    basis = bank["basis"][:,:r]
    assert (sig>1.e-9).all() and weights["key"].shape==(4,r)
    p = dict(key=(weights["key"]/sig) @ basis.T.contiguous(),
             gain=weights["gain"],offset=weights["offset"])
    assert all(v.shape==(4,d) and v.dtype==torch.float32 and v.isfinite().all() for v in p.values())
    return p


def attention(values,p):
    """Full-width scoring on a single sequence with the same quarter prior as Fixed."""
    t = len(values)
    scores = values @ p["key"].T
    for j in range(4):
        scores[j*t//4:(j+1)*t//4,j] += 4.
    return scores.T.softmax(-1)


def serialize(y,p):
    z = (y*p["gain"] + p["offset"]).contiguous().bfloat16()
    if sys.byteorder!="little" or z.shape!=p["gain"].shape or not z.isfinite().all():
        raise ValueError("Expected four finite BF16 vectors in little endian order")
    return z.view(torch.uint8).numpy().tobytes()


def quarter_record(x):
    """No trained parameters. Pool with only the quarter prior and the common reader geometry."""
    zero = x.new_zeros((4,x.size(1)))
    prior = attention(x,dict(key=zero))
    return serialize(prior @ x,dict(gain=torch.ones_like(zero),offset=zero))


class FullWidthWriter:
    def __init__(self,m,params):
        if set(params)!={"key","gain","offset"} or any(
                v.shape!=(4,D[m]) or v.dtype!=torch.float32 or v.device.type!="cpu" or not v.isfinite().all()
                for v in params.values()):
            raise ValueError("Incompatible full-width writer")
        self.model = m
        self.params = params

    @classmethod
    def from_fixed(cls,m,seed=17):
        from codec import arrays
        weights = arrays(HERE/"evidence"/"writers"/f"{m}-{seed}.npz")
        bank = arrays(HERE.parent/"reuse"/m/"frame_pca.npz")
        return cls(m,compile_width(m,bank,weights))

    @torch.no_grad()
    def ingest(self,acoustic):
        m,p = self.model,self.params
        if acoustic.ndim!=2 or len(acoustic)<4 or acoustic.size(1)!=D[m] or acoustic.dtype!=torch.bfloat16:
            raise ValueError("Expected at least four BF16 frames of the selected encoder width")
        x = acoustic.to(device="cpu",dtype=torch.float32)
        return serialize(attention(x,p) @ x,p)


@torch.no_grad()
def combinations(m,acoustic,packet,bank,weights,writer,*,decompose=False):
    """Vary the score source and the pooled values separately, in that order."""
    from fixed import encode,coords
    assert writer.model==m and packet.shape==(8*D[m],) and acoustic.device.type=="cpu"
    original,prob = encode(m,packet[None],bank,weights)
    key4 = prob[0]
    x = acoustic.float()
    keyfull = attention(x,writer.params)
    r = R[m]
    z = coords(m,packet[None])[0] * bank["rms"][:r]
    pooled = (keyfull @ z) @ bank["basis"][:,:r].T.contiguous() + bank["center"]
    full = writer.ingest(acoustic)
    assert serialize(keyfull @ x,weights)==full
    values = key4 @ x
    result = dict(frame=original.numpy().tobytes(),values=serialize(values,weights),
                  keys=serialize(pooled,weights),full_width=full)
    if decompose:
        basis = bank["basis"][:,:r]
        mu = bank["center"]
        old_mean = (torch.bmm(prob,z[None]) @ basis.T.contiguous() + mu)[0]
        # Use exactly the same attention and output map. Only the values change.
        assert serialize(old_mean,weights)==result["frame"]
        in_span = ((values-mu) @ basis) @ basis.T.contiguous() + mu
        outside = old_mean + (values-in_span)
        result.update(in_span=serialize(in_span,weights),outside=serialize(outside,weights))
        # The last baseline is independent of every fitted weight.
        result["quarter"] = quarter_record(x)
    return result

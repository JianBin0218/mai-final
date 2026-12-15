"""Compile constant-cue attention into four content scorers. No language model or question input.

A record is four row-major BF16 vectors in little-endian order, without a header.
The temporal geometry is shared by the fixed-duration corpus.
"""
import math
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

T = {"qwen":256, "dasheng":51}
D = {"qwen":4096, "dasheng":3584}
R = {m:min(1056,16*D[m]//T[m]) for m in T}


def compile_parameters(model, p, bank):
    """Fold the constant projection and key map into a linear function of whitened frames."""
    d, r = D[model], R[model]
    assert p["words.weight"].shape == (64,d) and p["keys.weight"].shape == (64,r)
    token = F.linear(torch.ones(1,d),p["words.weight"])
    probe = p["query"] + p["gate"]*token
    key = (probe @ p["keys.weight"])/math.sqrt(probe.size(-1))
    rms = bank["rms"][:r].clamp_min(1.e-7)
    basis = bank["basis"][:,:r].T.contiguous()
    amp = ((rms[:,None]*basis).square().sum(0) + bank["center"].square()).mean().sqrt()
    result = {"key":key, "gain":1.+p["gain"], "offset":amp*p["offset"]}
    assert sum(v.numel() for v in result.values())==4*r+8*d
    return result


def coords(model, packet):
    """Whitened transform coordinates with the length field zeroed out."""
    d, t, r = D[model], T[model], R[model]
    assert packet.device.type=="cpu" and packet.ndim==2 and packet.shape[1]==8*d
    assert packet.dtype==torch.uint8
    if not ((packet[:,-2].int()+256*packet[:,-1].int())==t).all():
        raise ValueError("The shared geometry requires the specified fixed recording length")
    v = packet[:,:(t*r+1)//2].clone()
    v[:,8*d-2:] = 119
    w = torch.stack((v & 15,v >> 4),-1).flatten(1)[:,:t*r].view(-1,t,r).float()-7
    return w.sign()*(w/3.4).square()


def encode(model, frames, bank, params, ablate=None, locality=4.):
    """Consume one transient frame record per recording, return only four embeddings."""
    assert sys.byteorder=="little"
    d, t, r = D[model], T[model], R[model]
    z = coords(model,frames)
    scores = z @ params["key"].T
    if ablate in ("uniform","prior"):
        scores.zero_()
    for j in range(4):
        scores[:, j*t//4:(j+1)*t//4,j] += locality
    alpha = scores.transpose(1,2).softmax(-1)
    a = torch.bmm(alpha,z*bank["rms"][:r]) @ bank["basis"][:,:r].T.contiguous() + bank["center"]
    if ablate not in ("identity","prior"):
        a = a*params["gain"] + params["offset"]
    assert ablate in (None,"uniform","identity","prior")
    blob = a.contiguous().bfloat16()
    assert blob.isfinite().all() and blob.shape==(len(frames),4,d)
    return blob.view(torch.uint8).view(len(frames),8*d),alpha


def decode(model, data):
    """A pure reinterpretation. No weights, audio, frame coordinates, or side metadata."""
    width = D[model]
    assert sys.byteorder=="little"
    if data.shape[-1]!=8*width or data.dtype!=torch.uint8 or not data.is_contiguous():
        raise ValueError("Expected contiguous raw BF16 bytes at the model's fixed record size")
    return data.view(torch.bfloat16).reshape(*data.shape[:-1],4,width)

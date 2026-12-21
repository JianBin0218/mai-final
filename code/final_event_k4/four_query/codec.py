"""Inference interface for the fixed four-vector writer on 10.25-second inputs.

Use one trained seed for a recording. Discard the writer and all temporary inputs after
ingestion. The only per-record argument needed by the reader is a buffer of 8D bytes.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from fixed import D,T,R,decode,encode

HERE = Path(__file__).resolve().parent
LIB = HERE.parent/"reuse"
sys.path.insert(0,str(LIB))
from memory import write_record


def arrays(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:torch.from_numpy(v) for k,v in f.items()}


class Writer:
    def __init__(self,model,seed=17,device="cpu",*,parameters=None):
        if model not in D:
            raise ValueError("Use qwen or dasheng")
        self.model = model
        src = Path(parameters) if parameters else HERE/"evidence"/"writers"/f"{model}-{seed}.npz"
        self.params = arrays(src)
        d = D[model]
        if set(self.params)!={"key","gain","offset"} or any(
                v.shape!=(4,R[model] if k=="key" else d) or v.dtype!=torch.float32 or not v.isfinite().all()
                for k,v in self.params.items()):
            raise ValueError("Writer parameters are incompatible with this backbone")
        self.bank = arrays(LIB/model/"frame_pca.npz")
        self.device = torch.device(device)
        self.transform = {k:v.to(self.device) for k,v in self.bank.items()}

    @torch.no_grad()
    def ingest(self,acoustic):
        """One BF16 tensor of projected encoder features. No language-model call."""
        m = self.model
        if acoustic.shape!=(T[m],D[m]) or acoustic.dtype!=torch.bfloat16 or not acoustic.isfinite().all():
            raise ValueError(f"Expected finite {T[m]} x {D[m]} BF16 feature tensor")
        tmp = write_record(acoustic.to(self.device),self.transform)
        return self.from_packet(tmp.cpu().numpy())

    @torch.no_grad()
    def from_packet(self,packet):
        """Convert a single existing Frame file without loading the encoder or decoder."""
        raw = np.frombuffer(packet,dtype=np.uint8)
        if raw.nbytes!=8*D[self.model]:
            raise ValueError("Wrong length for this encoder")
        data,_ = encode(self.model,torch.from_numpy(raw.copy())[None],self.bank,self.params)
        return data.numpy().tobytes()


def slots(model,record):
    """Four acoustic embeddings. Only the shared width is needed for decoding."""
    raw = np.frombuffer(record,dtype=np.uint8)
    if raw.size!=8*D[model]:
        raise ValueError("Wrong record length")
    value = decode(model,torch.from_numpy(raw.copy()))
    if not value.isfinite().all():
        raise ValueError("Non-finite BF16 value")
    return value


def answer(backbone,model,record,stem,layout):
    """Return unnormalized A/B scores for one question using the shared time geometry."""
    from read_fixed import one
    return one(backbone,model,record,stem,layout)


def decision(logits,layout):
    """The first option wins ties. Yes is first for layout zero and second for layout one."""
    if layout not in (0,1) or len(logits)!=2:
        raise ValueError("Need two option scores and layout 0 or 1")
    return bool(int(logits[1]>logits[0])==layout)

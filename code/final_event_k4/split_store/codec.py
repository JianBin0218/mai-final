"""Fixed-size record construction and readout. No audio or labels are used to decode."""

import torch
from torch.nn import functional as F


def temporal_means(sequence, n):
    return F.adaptive_avg_pool1d(sequence.float().T.unsqueeze(0), n)[0].T.contiguous()


def fit_basis(sequences):
    sample = []
    for seq in sequences:
        positions = ((torch.arange(16, device=seq.device) * 2 + 1) * len(seq)) // 32
        sample.append(seq[positions].float())
    assert len(sample) == 192
    x = torch.cat(sample)
    center = x.mean(0)
    rank = (4 * x.shape[1] - 1) // 64
    with torch.random.fork_rng(devices=[x.device]):
        torch.manual_seed(117)
        _, _, vectors = torch.pca_lowrank(
            x - center, q=rank + 16, center=False, niter=4
        )
    return {"center": center, "basis": vectors[:, :rank].contiguous()}


def pack(means, score, params):
    width = len(params["center"])
    assert means.shape == (64, width)
    coeff = (means - params["center"]) @ params["basis"]
    record = means.new_zeros(4 * width, dtype=torch.bfloat16)
    record[0] = score
    record[1 : 1 + coeff.numel()] = coeff.reshape(-1)
    assert torch.isfinite(record).all()
    return record.view(4, width)


def decode(record, params):
    width, rank = params["basis"].shape
    assert record.shape == (4, width) and record.dtype == torch.bfloat16
    flat = record.flatten()
    assert not flat[1 + 64 * rank :].count_nonzero()
    coeff = flat[1 : 1 + 64 * rank].view(64, rank).float()
    return coeff @ params["basis"].T + params["center"]


def read_record(record, original, query, acoustic_read, force_acoustic=False):
    branch = "same" if original == query and not force_acoustic else "audio"
    return read_branch(record, branch, query, acoustic_read)


def read_branch(record, branch, query, acoustic_read):
    if branch == "audio":
        return acoustic_read(record, query)
    if branch not in ("same", "opposite"):
        raise ValueError(branch)
    yes = bool(record[0, 0] > 0) ^ (branch == "opposite")
    signed = 1.0 if yes else -1.0
    return [(signed, -signed), (-signed, signed)]

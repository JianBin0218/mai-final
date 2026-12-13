"""Two byte-matched records, with explicit duration and shared ESC basis."""

import torch
from torch.nn import functional as F


def length(record):
    tail = record.flatten()[-2:].float().tolist()
    assert all(int(x) == x and 0 <= x < 256 for x in tail)
    return int(tail[0]) * 256 + int(tail[1])


def with_length(record, n):
    assert 0 < n < 65536 and record.dtype == torch.bfloat16
    record.flatten()[-2:] = record.new_tensor(divmod(n, 256))
    return record


def make_native(full, header, p):
    n, d = full.shape
    rank = min(p["basis"].shape[1], (4 * d - 3) // n)
    assert rank > 0
    coeff = (full.float() - p["center"]) @ p["basis"][:, :rank]
    rec = full.new_zeros(4 * d, dtype=torch.bfloat16)
    rec[0] = header
    rec[1 : 1 + n * rank] = coeff.flatten()
    return with_length(rec.reshape(4, d), n)


def reconstruct(record, p, arm):
    n = length(record)
    width, limit = p["basis"].shape
    assert record.shape == (4, width) and record.dtype == torch.bfloat16
    counts = 64 if arm in ("fixed", "stretch") else n
    rank = min(limit, (record.numel() - 3) // counts)
    a = record.flatten()
    assert not a[1 + counts * rank : -2].count_nonzero()
    seq = (
        a[1 : 1 + counts * rank].view(counts, rank).float() @ p["basis"][:, :rank].T
        + p["center"]
    )
    if arm == "stretch":
        return F.interpolate(seq.T[None], size=n, mode="nearest")[0].T.contiguous()
    if arm == "down":
        return F.adaptive_avg_pool1d(seq.T[None], 64)[0].T.contiguous()
    assert arm in ("fixed", "native")
    return seq

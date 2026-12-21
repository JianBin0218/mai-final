"""Exercise the complete file boundary on CPU with two artificial recordings and a causal sum."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

import natural_eval as ev
import natural_replay as replay
import sys
import reader
from cohorts import sha, write_scores
from full_width import FullWidthWriter


class Fixture:
    def __init__(self, m):
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.d = ev.D[m]
        self.n = ev.T[m]
        self.head = torch.eye(2, self.d)
        self.m = SimpleNamespace(lm=SimpleNamespace(model=self))
        self.encoded = []

    @lru_cache(None)
    def audio(self, path):
        self.encoded.append(path)
        i = int(Path(path).read_text())
        z = torch.randn(self.n+5+i, self.d)
        z[:, 0] += 2*i
        z[0, 1] = i
        return z.bfloat16()

    def read(self, recordings, prompts):
        return torch.tensor([[float(z[0, 1]) if z is not None else -1., float(t.startswith("fake1"))]
                             for z, t in zip(recordings, prompts, strict=True)])

    @lru_cache(None)
    def template(self, text):
        tail = torch.zeros(3, self.d)
        tail[0, 0] = float("A. yes" in (text or ""))
        tail[1, 1] = float((text or "").startswith("fake1"))
        return torch.zeros(2, self.d), tail

    def __call__(self, inputs_embeds, **unused):
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))


def matched(x, z, stems, weights, cross):
    assert cross and len(weights)==6
    return reader.direct(x, z, stems).repeat(6, 4, 1, 1, 1)


def exercise(m, root):
    rows = []
    for i in range(2):
        path = root/f"fake{i}"
        path.write_text(str(i))
        rows.append(dict(key=path.name, path=str(path), wave=sha(path),
                         stems=[f"fake{i},{j}" for j in range(4)]))
    pairs = {"fake0":"fake1", "fake1":"fake0"}
    stub = root/f"{m}.npz"
    writer = FullWidthWriter.from_fixed(m, 17)
    write_scores(stub, {k:v.numpy() for k,v in writer.params.items()}, dict(fixture=True))
    original = ev.fitted_path

    def path_for(model, arm, seed, epoch):
        return original(model, arm, seed, epoch) if arm=="wide" else stub

    files = {f"{a}-{s}":sha(path_for(m, a, s, 1)) for a in ("wide", *ev.ARMS, *ev.LABELLED) for s in ev.SEEDS}
    settings = dict(geometry=ev.T[m], bytes=8*ev.D[m], writers=files, epochs=1, supervised_epochs=1,
                    simple="partial_0.5" if m=="qwen" else "partial")
    fixture = (rows, pairs, dict(model=m, settings=settings, fixture=True))
    with (patch.object(ev, "inputs", return_value=fixture),
          patch.object(replay, "inputs", return_value=fixture),
          patch.object(ev, "fitted_path", path_for),
          patch.object(reader, "checkpoints", return_value=ev.SEEDS),
          patch.dict(sys.modules, crowd_score=SimpleNamespace(writer=matched, direct=reader.direct)),
          patch.object(torch.cuda, "get_device_name", return_value="CPU fixture")):
        x = Fixture(m)
        ev.ingest(x, m)
        assert x.encoded==[row["path"] for row in rows]
        ev.archive(m, "ingest").unlink()
        ev.ingest(x, m)
        assert len(x.encoded)==2
        ev.rebuild(m)
        y = Fixture(m)
        ev.retrieve(y, m)
        assert y.audio==y.prefix==ev.no_reread and not y.encoded
        ev.archive(m, "read").unlink()
        ev.retrieve(y, m)
        _, _, out, _, info = replay.stored(m)
        assert info["records"]==74
        for i in range(2):
            assert (out["native"][i,...,0]==i).all() and (out["text"][i,...,0]==-1).all()
            assert (out["swap_native"][i,...,0]==1-i).all() and (out["swap_native"][i,...,1]==i).all()
        assert np.array_equal(out["difference"], out["direct"])
        assert np.allclose(out["wide"][...,0,0]-out["wide"][...,1,0], 1., atol=1.e-5)
        assert np.array_equal(out["wide"][::-1,...,0], out["swap_wide"][...,0])
        assert np.allclose(out["wide"][1,...,1]-out["swap_wide"][0,...,1], 1., atol=1.e-5)
        sample = ev.packet(m, "wide-17")
        sample.write_bytes(sample.read_bytes()[:-1])
        try:
            ev.rebuild(m)
        except AssertionError:
            pass
        else:
            raise AssertionError("Truncated file passed reconstruction")


if __name__=="__main__":
    assert __debug__ and not torch.cuda.is_available()
    torch.manual_seed(17)
    with TemporaryDirectory() as folder:
        base = Path(folder)
        ev.CACHE = base/"generated"
        ev.OUT = replay.OUT = base/"evidence"
        for model in ev.D:
            exercise(model, base)
    print("Verified ingestion, restart, byte reconstruction, exchange, isolated reading and corruption on CPU.")

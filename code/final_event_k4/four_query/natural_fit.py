"""Definitions shared by training, selection, and CPU-only verification of the pilot."""
import numpy as np
from cohorts import K,HERE,read,sha,get_scores
from natural_teach import OUT, CACHE, SUPPORT, teacher
from pairing import MODELS,SEEDS

DEV = K / "reuse/field.json"
ARMS = {"direct":1., "difference":.25}
PILOT = SEEDS[0]
EPOCHS = (1,2,4)
WIDTH = dict(qwen=4096,dasheng=3584)
TIMING = dict(qwen=256,dasheng=51)
CONFIG = dict(epochs=4, batch=8, lr=.003, score_lr=.012, clip=1., beta2=.98, decay=.001, end=.12)


def pilot_dir(m,arm,seed):
    assert m in MODELS and arm in ARMS and seed in SEEDS
    return CACHE / m / "fits" / f"{arm}-{seed}"


def identity(m,arm,seed):
    files = ["natural_train","natural_fit","four","full_width","read_fixed","natural_pilot"]
    return dict(model=m,arm=arm,weight=ARMS[arm],seed=seed,config=CONFIG,geometry=TIMING[m],
          inputs={s:sha(HERE/(s+".py")) for s in files},support=SUPPORT,
          teacher=sha(OUT/f"{m}-teacher.npz"),development=sha(DEV),
          wide=sha(HERE/f"evidence/writers/{m}-{seed}.npz"),bank=sha(K/f"reuse/{m}/frame_pca.npz"))


def order(seed):
    # Identical requests, sequences and layouts across objectives at each seed.
    generator = np.random.default_rng(seed)
    count = 472*4
    initial = generator.integers(0,2,size=count)
    for ep in range(1,CONFIG["epochs"]+1):
        idx = generator.permutation(count).reshape(-1,CONFIG["batch"])
        yield ep, idx, (initial[idx]+ep-1) % 2


def teaching_targets(data):
    """Arrange teacher scores by flattened stem, layout and own/exchange status."""
    assert data.shape == (472,2,4,2,2)
    y = data.transpose(0,2,3,1,4).reshape(472*4,2,2,2)
    return (y[...,0]-y[...,1])*np.array([1.,-1.],dtype=np.float32)[None,:,None]


def margin(logits):
    return (logits[...,0]-logits[...,1])*np.array([1.,-1.])


def correct_rates(rows,logits):
    # Each positive-negative combination receives equal weight within each layout.
    assert len(rows)==len(logits) and logits.shape[1:]==(4,2,2)
    bits = np.array([r["bits"] for r in rows],dtype=bool)
    assert (bits.sum(1)==2).all()
    yes = logits.argmax(-1)==[0,1]
    tp = (yes & bits[:,:,None]).sum(1)
    fp = (yes & ~bits[:,:,None]).sum(1)
    return dict(pair=float((tp*(2-fp)).mean()*25),hit=float(tp.mean()*50),fp=float(fp.mean()*50))


def verify(m,arm,seed,epoch,folder=None):
    folder = folder or pilot_dir(m,arm,seed)
    name = f"epoch{epoch:02}"
    trace = read(folder / "fit.json")
    assert trace["identity"] == identity(m,arm,seed)
    assert 0 < epoch <= trace["completed"] <= CONFIG["epochs"]
    assert [x["epoch"] for x in trace["epochs"]]==list(range(1,trace["completed"]+1))
    row = trace["epochs"][epoch-1]
    params,proof = get_scores(folder / (name+".npz"))
    assert proof["identity"] == trace["identity"] and proof["epoch"] == epoch
    assert row["checkpoint"] == proof["scores"]
    assert set(params)=={"key","gain","offset"}
    assert all(v.shape==(4,WIDTH[m]) and np.isfinite(v).all() and v.dtype==np.float32 for v in params.values())
    values,meta = get_scores(folder / (name+"-dev.npz"))
    assert meta["writer"] == proof["scores"] and meta["source"]==sha(DEV)
    assert row["scores"]==meta["scores"] and set(values)=={"logits"}
    v = values["logits"]
    assert v.shape==(80,4,2,2) and np.isfinite(v).all()
    assert row["development"] == correct_rates(read(DEV)["recordings"],v)
    return row


def select(m,root=None):
    """One common stopping epoch for the two methods. Break ties in favor of shorter runs."""
    teacher(m)
    curve = []
    for epoch in EPOCHS:
        rows = {a:verify(m,a,PILOT,epoch,root/f"{a}-{PILOT}" if root else None) for a in ARMS}
        curve.append(dict(epoch=epoch,arms=rows,
                     average=float(np.mean([v["development"]["pair"] for v in rows.values()]))))
    choice = max(curve,key=lambda d:(d["average"],-d["epoch"]))
    return dict(model=m,seed=PILOT,epoch=choice["epoch"],candidates=curve)

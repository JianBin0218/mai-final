"""Bind the fitted writers, scoring rules and held-out recordings before evaluation."""
import argparse
from cohorts import HERE, K, read, sha
from natural_dev import decisions, DEVELOP
from natural_fit import OUT, DEV, CACHE, MODELS, SEEDS, WIDTH, TIMING, ARMS
from natural_metrics import BOOT, exchange_indices
from natural_label import LABELLED, LABELS, CHOICES, folder, decisions as supervised_decisions
from natural_sources import audit, support_only
from sources import freeze

LOCK = OUT/"lock.json"
DESIGN = HERE/"natural_protocol.md"
REV = K/"coupling/fit_design.json"


def fitted_path(m,a,s,epoch):
    if a=="wide":
        return HERE/f"evidence/writers/{m}-{s}.npz"
    if a in LABELLED:
        return folder(m,a,s,False)/f"epoch{epoch:02}.npz"
    assert a in ARMS
    return DEVELOP/m/f"{a}-{s}"/f"epoch{epoch:02}.npz"


def model_settings(m,dev,extra):
    example = dev["models"][m]
    simple = example["simple"]["selected"]
    cal = {arm:r["chosen"]["bias"] for arm,r in example["reference"]["calibration"].items()}
    epochs = example["stop"]["epoch"]
    files = {f"{a}-{s}":sha(fitted_path(m,a,s,epochs)) for a in ("wide",*ARMS) for s in SEEDS}
    supervised_epochs = extra["models"][m]["stop"]["epoch"]
    files.update({f"{a}-{s}":sha(fitted_path(m,a,s,supervised_epochs)) for a in LABELLED for s in SEEDS})
    early = K / "coupling" / m / "fit"
    matched = {}
    for seed in SEEDS:
        root = early/str(seed)
        matched[str(seed)] = read(root/"matched.json")["checkpoint"]
    return dict(revision=read(REV)["revisions"][m],epochs=epochs,width=WIDTH[m],geometry=TIMING[m],
                bytes=8*WIDTH[m],requests=1,acoustic_slots=4,calibration=cal,simple=simple,
                supervised_epochs=supervised_epochs,writers=files,matched=matched,bank=sha(K/f"reuse/{m}/frame_pca.npz"))


def protocol():
    plan = read(OUT/"sources.json")
    info = read(OUT/"audio.json")
    audit(plan,info)
    assert read(OUT/"support.json")==support_only(plan,info)
    rows = plan["recordings"]
    pairs = info["swaps"]["recordings"]
    assert len(rows)==100 and len(exchange_indices(rows,pairs))==100
    dev = decisions()
    assert dev==read(OUT/"development.json")
    extra = supervised_decisions()
    assert extra==read(CHOICES)
    files = [DESIGN,HERE/"natural_design.md",HERE/"natural_supervision.md",REV,DEV,OUT/"development.json",
             CHOICES,LABELS,HERE/"natural_label.py",HERE/"natural_supervised.py",HERE/"natural_replicate.py"]
    files += [OUT/f for f in ("sources.json","audio.json","support.json")]
    files += [HERE/(name+".py") for name in
              ("natural_sources","natural_lock","natural_eval","natural_metrics","natural_replay","natural_dev",
               "natural_fit","natural_teach","natural_train","natural_pilot","four","full_width","fixed",
               "read_fixed","cohorts","launch","codec")]
    files += [K/"reuse"/(name+".py") for name in
              ("reader","positions","worker","crowd_score","crowd_report","nat_report")]
    files += [K/"coupling/measures.py",K/"run.py",K/"third_model/run_dasheng.py"]
    return dict(version=2,recordings=100,pairs=50,stems=400,layouts=2,bootstrap=BOOT,seeds=list(SEEDS),
                choice=dev["objective"],models={m:model_settings(m,dev,extra) for m in MODELS},
                source={str(p):sha(p) for p in files})


def inputs(m):
    lock = read(LOCK)
    assert lock==protocol()
    rows = read(OUT/"sources.json")["recordings"]
    info = read(OUT/"audio.json")
    rec = [dict(r,**info["files"][r["key"]]) for r in rows]
    assert [r["key"] for r in rec]==[f"t{i:03}" for i in range(100)]
    pairs = info["swaps"]["recordings"]
    return rec,pairs,dict(model=m,lock=sha(LOCK),settings=lock["models"][m],
                         choice=lock["choice"],seeds=lock["seeds"])


def register():
    result = protocol()
    if not LOCK.exists():
        for m in MODELS:
            assert not (CACHE/m/"test").exists()
            assert not list(OUT.glob(m+"-test*"))
    freeze(LOCK,result)
    print("Frozen",result["choice"],"on both readers",sha(LOCK))


if __name__=="__main__":
    assert __debug__
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","check"))
    if p.parse_args().action=="freeze":
        register()
    else:
        assert read(LOCK)==protocol()
        print("Verified lock",sha(LOCK))

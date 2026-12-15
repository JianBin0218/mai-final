"""Independent source, serialization and scoring checks for the CPU replay."""
import hashlib
import re
from pathlib import Path
from collections import Counter
import numpy as np
from cohorts import K, HERE, read, sha
from measures import BITS
from rates import transform, SEEDS
from selection import ARMS, EPOCHS, PILOTS

A = K/"reuse"
D = K/"coupling"
OUT = HERE/"evidence"
PARENTS = "463ebf608e296e9143596a92b76ecf979f181b90c650736fc4c60ae0032006ac"
TRAINING = "5cff1f060583d7443b41c3b8ff4d5f8e1b8cfa327b6d5e397ed387f433289aa1"
FINGERPRINTS = "2e4b3f14293dbee27c2548a6c2cffe327dcc401770ff33d9aa777cf418da6e7c"
WIDTH = {"qwen":4096,"dasheng":3584}
T = {"qwen":256,"dasheng":51}


def rows(groups):
    return [r for group in groups for r in group]


def screen_sources(path):
    assert sha(path)==PARENTS and sha(HERE/"training_sources.json")==TRAINING
    proposal = read(path)["groups"]
    records = rows(proposal)
    assert len(records)==len({r["id"] for r in records})==len({r["uploader_hash"] for r in records})==320
    initial = read(D/"training.json")
    names = {q["category"]:q["stem"] for c in initial for q in c["questions"]}
    ext = read(HERE/"training_sources.json")
    extra = rows([g["sources"] for g in ext["groups"]])
    ids = {r["parent"] for r in extra}
    assert all(isinstance(i,str) for i in ids)
    assert len(ids)==841 and len(extra)==1152
    assert sha(HERE/"training_pcm.json")==FINGERPRINTS
    pcm = read(HERE/"training_pcm.json")
    assert set(pcm)=={r["name"] for r in extra} and len(set(pcm.values()))==841
    first = read(K/"groups.json")
    prohibited = {str(r["src_file"]) for groups in first.values() for r in rows(groups)}
    old = read(A/"exclusions.json")
    known = set(old["uploader_hashes"])
    never = set(old["parent_ids"])
    assert ids<=never
    used = set()
    for data in (read(D/"sources.json"),read(A/"sources.json"),read(A/"reserve.json")["parts"]):
        for groups in data.values():
            prohibited.update(r["id"] for r in rows(groups))
            used.update(r["uploader_hash"] for r in rows(groups) if "uploader_hash" in r)
    assert ids.isdisjoint(prohibited)
    for k in ("crowd.json","field.json","reply_inputs.json"):
        for r in read(A/k)["recordings"]:
            used.add(r["author"])
            prohibited.update(re.findall(r"/sounds/([0-9]+)",r["source"]))
    pairs = set(map(tuple,old["training_pairs"]))
    assert len(pairs)==182
    for i,g in enumerate(ext["groups"]):
        assert g["template"]==i%48 and g["repeat"]==i//48
        assert [r["category"] for r in g["sources"]]==[q["category"] for q in initial[(i%48)*4]["questions"]]
        assert all(tuple(sorted([x["category"],y["category"]])) in pairs
                   for x in g["sources"][:2] for y in g["sources"][2:])
    for g in proposal:
        assert len(g)==len({r["target"] for r in g})==4
        for r in g:
            assert r["id"] not in prohibited|never
            assert r["uploader_hash"] not in used and r["strict"]==(r["uploader_hash"] not in known)
            assert r["stem"]==names[r["target"]] and r["source_label"] in r["tags"]
        assert all(tuple(sorted((x["target"],y["target"]))) not in pairs for x in g[:2] for y in g[2:])
    strict = [g for g in proposal if all(r["strict"] for r in g)]
    assert len(strict)==12 and sum(r["strict"] for r in records)==69
    assert len({r["target"] for r in rows(strict)})==6 and len({r["target"] for r in records})==26
    return proposal


def verify_sources():
    proposal = screen_sources(OUT/"parents.json")
    metadata = read(OUT/"mixtures.json")
    assert metadata["proposal"]==PARENTS
    assert metadata["requested"]==len(proposal)
    excluded = set(metadata["excluded"])
    groups = metadata["groups"]
    assert [g["index"] for g in groups]==[i for i in range(len(proposal)) if i not in excluded]
    known = set(read(A/"field_history.json")["pcm"])
    for name in ("crowd","field","reply_inputs"):
        known.update(v["pcm"] for v in read(A/(name+".json"))["recordings"])
    known.update(read(HERE/"training_pcm.json").values())
    assert len(known)==metadata["prior"]==5980
    samples,labels,durations = set(),Counter(),[]
    for g in groups:
        parents = proposal[g["index"]]
        assert g["strict"]==all(r["strict"] for r in parents)
        for src,ref in zip(g["sources"],parents,strict=True):
            assert src["sha256"]==ref["sha256"] and src["pcm"] not in samples|known
            samples.add(src["pcm"])
            durations.append(src["frames"]/44100)
            labels[ref["target"]] += 1
        for i,clip in enumerate(g["clips"]):
            assert np.array_equal(clip["bits"],BITS[i])
            assert np.array_equal(np.flatnonzero(BITS[i]),clip["slots"])
            assert clip["stems"]==[r["stem"] for r in parents]
    assert len(samples)==4*len(groups) and len({c["wave"] for g in groups for c in g["clips"]})==4*len(groups)
    return dict(groups=len(groups),excluded=sorted(excluded),strict=sum(r["strict"] for r in groups),
                n=len(samples),labels=labels,seconds=np.percentile(durations,[0,25,50,75,100]).tolist())


def direct_count(v):
    """Enumerate substitutions independently of the project's score tensor conventions."""
    g,n = v.shape[:2]
    signed = v[...,1]>v[...,0]
    matched = v.ndim==7
    assert v.shape[2:]==((4,4,4,2,2) if matched else (4,4,2,2))
    p = np.zeros((g,n))
    m = np.zeros_like(p)
    acc = np.zeros_like(p)
    for i,(a,b) in enumerate(((0,2),(0,3),(1,2),(1,3))):
        for target in range(4):
            twin = i^(2 if target<2 else 1)
            for order in (0,1):
                def success(c,earlier):
                    bit = (signed[:,:,c,earlier,target,order] if matched else signed[:,:,c,target,order])==order
                    return bit==((target in (a,b))==(c==i))
                m += success(i,target)&success(twin,target)
                for initial in ((2,3) if target<2 else (0,1)):
                    ok = success(i,initial)
                    acc += ok
                    p += ok & success(twin,initial)
    return m/32,p/64,acc/64


def check_logits(logits):
    scores = transform(logits)
    for k,v in logits.items():
        if k=="intervention":
            g,s = v.shape[:2]
            a = np.repeat(v[:,:,:,:,0][:,:,:,None],4,3)
            for q in range(4):
                for r in range(2):
                    a[:,:,:,(2 if q<2 else 0)+r,q] = v[:,:,:,q,1+r]
            tests = [("current",v[:,:,:,:,0]),("earlier",a),("neutral",v[:,:,:,:,3]),("no_content",v[:,:,:,:,4])]
        else:
            tests = [(k,v)]
        for name,value in tests:
            true = direct_count(value)
            for field,expected in zip(("M","P","single"),true):
                assert np.array_equal(scores[name][field],expected), (name,field)
    return scores


def validate_trials(m,split,values,meta,training):
    assert meta["seeds"]==list(SEEDS) and meta["split"]==split and meta["model"]==m
    assert meta["bytes"]==8*WIDTH[m]
    assert meta["groups"]==len(meta["waves"])==len(values["fixed"])
    assert len(set(rows(meta["waves"])))==4*meta["groups"]
    jobs = {(job["arm"],job["seed"]):job for job in training["training"]}
    seen = set()
    for proof in meta["jobs"]:
        job = proof["job"]
        arm,seed = job["arm"],job["seed"]
        assert (arm,seed) not in seen
        seen.add((arm,seed))
        prior = jobs[(arm,seed)]
        assert all(job[k]==prior[k] for k in ("seed","epoch","arm","name"))
        assert job["model"]==m and job["split"]==split
        info = proof if arm=="current" else proof["files"]
        assert info["checkpoint"]==prior["fit"]["records"][job["epoch"]]["checkpoint"]
        assert info["source"]==meta["packet_id"]
        if arm!="current":
            assert info["bytes"]==8*WIDTH[m] and info["frames"]==T[m]
            assert info["encoder_weights"]==4*info["rank"]+8*WIDTH[m]
            assert info["outputs"]["fixed"]["actual_bytes"]==meta["bytes"]*4*meta["groups"]
            assert info["bank"]==sha(A/m/"frame_pca.npz")
            if arm=="fixed":
                assert info["shared"]==prior["writer"]
    assert seen==set(jobs)=={(k,i) for k in ARMS for i in SEEDS}
    for k,clf in meta.get("classifier",{}).items():
        decisions = (np.array(clf["scores"])>clf["threshold"]).reshape(meta["groups"],4,4)
        assert np.array_equal(values[k][:,0,:,:,0,0],decisions)
        assert np.array_equal(values[k][:,0,:,:,1,1],decisions)
    if split=="fresh":
        groups = read(OUT/"mixtures.json")["groups"]
        assert meta["strict"]==[g["strict"] for g in groups]
        assert meta["waves"]==[[v["wave"] for v in g["clips"]] for g in groups]
        assert meta["encoding"]["job"]["source"]==sha(OUT/"mixtures.json")
    return check_logits(values)

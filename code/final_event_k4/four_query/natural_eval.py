"""Ingest a held-out recording once. Later read a four-vector file and only the current question."""
import argparse
import os
import sys
from pathlib import Path
import numpy as np
import torch

from worker import check_guard, load_model
from cohorts import get_scores, write_scores, sha, read
from full_width import FullWidthWriter, quarter_record, serialize
from fixed import D, T
from four import Direct, encode_stems, no_reread
from read_fixed import score
from natural_pilot import variants
from natural_lock import inputs, fitted_path, OUT, CACHE, SEEDS, ARMS
from natural_metrics import exchange_indices, WRITERS
from natural_label import LABELLED


def wall(m):
    return CACHE/m/"test"


def archive(m,stage):
    assert stage in ("ingest","read")
    return OUT/f"{m}-test-{stage}.npz"


def tags():
    return ["quarter"]+[f"{a}-{s}" for a in WRITERS for s in SEEDS]


def simple_parts(settings):
    kind,_,ratio = settings["simple"].partition("_")
    return kind,float(ratio or 1.)


class Writers:
    """No question input. Build separate equal-byte alternatives from the same encoder output."""
    def __init__(self,m,settings):
        from codec import arrays
        self.m = m
        self.kind,_ = simple_parts(settings)
        self.models = {}
        for seed in SEEDS:
            for arm in ("wide",*ARMS,*LABELLED):
                epoch = settings["supervised_epochs"] if arm in LABELLED else settings["epochs"]
                path = fitted_path(m,arm,seed,epoch)
                tag = f"{arm}-{seed}"
                assert sha(path)==settings["writers"][tag]
                if arm=="wide":
                    self.models[tag] = FullWidthWriter.from_fixed(m,seed)
                else:
                    self.models[tag] = FullWidthWriter(m,arrays(path))
        assert settings["bytes"]==8*D[m] and settings["geometry"]==T[m]

    @torch.no_grad()
    def ingest(self,frames):
        assert frames.device.type=="cpu" and frames.dtype==torch.bfloat16 and frames.isfinite().all()
        data = {"quarter":quarter_record(frames.float())}
        for name,writer in self.models.items():
            data[name] = writer.ingest(frames)
            if name.startswith("wide-"):
                p = writer.params
                z = variants(frames.float(),p)
                assert serialize(z["wide"],p)==data[name]
                data[name.replace("wide-","simple-")] = serialize(z[self.kind],p)
        assert set(data)==set(tags()) and all(len(b)==8*D[self.m] for b in data.values())
        return data


def feature_path(m,key):
    return wall(m)/"encoder"/(key+".bf16")


def packet(m,tag):
    return wall(m)/"files"/(tag+".bin")


def read_packet(m,tag,reference,n):
    p = packet(m,tag)
    assert sha(p)==reference["files"][tag] and p.stat().st_size==n*8*D[m]
    return np.fromfile(p,dtype=np.uint8).reshape(n,8*D[m])


def rebuild(m):
    rows,_,inv = inputs(m)
    _,proof = get_scores(archive(m,"ingest"))
    assert proof["identity"]==inv
    writers = Writers(m,inv["settings"])
    original = {a:read_packet(m,a,proof,len(rows)) for a in tags()}
    for i,row in enumerate(rows):
        path = feature_path(m,row["key"])
        assert sha(path)==proof["features"][i]
        raw = torch.frombuffer(bytearray(path.read_bytes()),dtype=torch.bfloat16).view(-1,D[m])
        assert len(raw)==proof["frames"][i]
        one = writers.ingest(raw)
        for tag,buf in one.items():
            assert original[tag][i].tobytes()==buf
    print(m,"reconstructed",len(rows)*len(tags()),"records exactly")


@torch.no_grad()
def ingest(x,m):
    from crowd_score import writer, direct
    from reader import checkpoints
    rows,pairs,inv = inputs(m)
    dest = archive(m,"ingest")
    if dest.exists() and dest.with_suffix(".json").exists():
        rebuild(m)
        return
    swap = exchange_indices(rows,pairs)
    writers = Writers(m,inv["settings"])
    weights = checkpoints(m,SEEDS,"matched",x.device)
    for directory in ("encoder","files","parts"):
        (wall(m)/directory).mkdir(parents=True,exist_ok=True)
    pieces = []
    refs = []
    buffers = {key:bytearray() for key in tags()}
    for i,c in enumerate(rows):
        stem = c["key"]
        path = feature_path(m,stem)
        part = wall(m)/"parts"/(stem+".npz")
        assert sha(Path(c["path"]))==c["wave"]
        if part.exists() and part.with_suffix(".json").exists():
            item,meta = get_scores(part)
            assert meta["identity"]==inv and meta["key"]==stem and meta["feature"]==sha(path)
            acoustic = torch.frombuffer(bytearray(path.read_bytes()),dtype=torch.bfloat16).view(-1,D[m])
            packets = writers.ingest(acoustic)
        else:
            raw = x.audio(c["path"])
            x.audio.cache_clear()
            acoustic = raw.cpu().contiguous()
            assert acoustic.dtype==torch.bfloat16 and len(acoustic)>T[m] and acoustic.size(1)==D[m]
            path.write_bytes(acoustic.view(torch.uint8).numpy().tobytes())
            # Finish every question-free writer before asking for any prompt.
            packets = writers.ingest(acoustic)
            queries = c["stems"]
            scores = dict(matched=writer(x,raw,queries,weights,True),
                          native=direct(x,raw,queries), text=direct(x,None,queries),
                          partner=direct(x,raw,rows[swap[i]]["stems"]))
            item = {a:v.float().cpu().numpy() for a,v in scores.items()}
            meta = write_scores(part,item,dict(identity=inv,key=stem,feature=sha(path),
                                frames=len(raw),device=torch.cuda.get_device_name(),torch=str(torch.__version__)))
            del raw,scores
            x.template.cache_clear()
        assert len(acoustic)==meta["frames"]
        for name,b in packets.items():
            buffers[name].extend(b)
        pieces.append(item)
        refs.append(meta)
        if (i+1)%10==0 or i==0:
            print(m,"ingested",i+1,"/",len(rows),flush=True)
    files = {}
    for tag,buf in buffers.items():
        p = packet(m,tag)
        p.write_bytes(buf)
        assert len(buf)==len(rows)*8*D[m]
        files[tag]=sha(p)
    data = {a:np.stack([v[a] for v in pieces]) for a in ("matched","native","text")}
    data["swap_native"] = np.stack([pieces[j]["partner"] for j in swap])
    assert all(np.array_equal(data["swap_native"][j],pieces[i]["partner"]) for i,j in enumerate(swap))
    proof = dict(identity=inv,files=files,features=[r["feature"] for r in refs],frames=[r["frames"] for r in refs],
                 devices=sorted({r["device"] for r in refs}),torch=sorted({r["torch"] for r in refs}))
    write_scores(dest,data,proof)
    print(m,"completed references and",len(rows)*len(files),"four-vector files",flush=True)


@torch.no_grad()
def retrieve(x,m):
    # New process. No prefix, audio encoder, writer, activation or any other question is needed per request.
    x.audio = x.prefix = no_reread
    rows,pairs,inv = inputs(m)
    swap = exchange_indices(rows,pairs)
    base = archive(m,"ingest")
    dest = archive(m,"read")
    proof = read(base.with_suffix(".json"))
    assert proof["scores"]==sha(base) and proof["identity"]==inv and set(proof["files"])==set(tags())
    assert proof["devices"]==[torch.cuda.get_device_name()] and proof["torch"]==[str(torch.__version__)]
    if dest.exists() and dest.with_suffix(".json").exists():
        _,meta = get_scores(dest)
        assert meta["ingestion"]==proof
        return
    (wall(m)/"read").mkdir(parents=True,exist_ok=True)
    stems = [c["stems"] for c in rows]
    vocab = sorted({q for row in stems for q in row})
    ids = encode_stems(vocab,stems,x.device)
    _,ratio = simple_parts(inv["settings"])
    readers = {r:Direct(x,vocab,int(round(r*T[m])),True) for r in sorted({1.,ratio})}
    x.template.cache_clear()
    output = {}
    devices = set()
    for tag in tags():
        path = wall(m)/"read"/(tag+".npz")
        record = read_packet(m,tag,proof,len(rows))
        r = ratio if tag.startswith("simple-") else 1.
        claim = dict(tag=tag,ratio=r,sha=proof["files"][tag],identity=inv)
        if path.exists() and path.with_suffix(".json").is_file():
            logits,info = get_scores(path)
            assert info["input"]==claim
        else:
            logits = {p+tag:score(readers[r],m,z,ids,batch=12)
                      for p,z in (("",record),("swap_",record[swap]))}
            info = write_scores(path,logits,dict(input=claim,device=torch.cuda.get_device_name(),
                                torch=str(torch.__version__)))
        assert set(logits)=={tag,"swap_"+tag}
        devices.add((info["device"],info["torch"]))
        output.update(logits)
        print(m,"bytes read and exchanged",tag,flush=True)
    write_scores(dest,output,dict(ingestion=proof,calls_per_request=1,batch=12,
                                  devices=[list(d) for d in sorted(devices)]))


if __name__=="__main__":
    assert __debug__
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=D)
    p.add_argument("stage",choices=("both","ingest","read","rebuild"))
    args = p.parse_args()
    if args.stage=="rebuild":
        assert not torch.cuda.is_available()
        rebuild(args.model)
    else:
        check_guard()
        (retrieve if args.stage=="read" else ingest)(load_model(args.model),args.model)
        if args.stage=="both":
            # Keep the same exclusive GPU lease, replacing this process image so the
            # reader cannot inherit encoder activations or any ingestion-time state.
            os.set_inheritable(int(os.environ["REUSE_GUARD"]),True)
            os.execv(sys.executable,[sys.executable,"-u",__file__,args.model,"read"])

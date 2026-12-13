"""Verify recent source IDs, exact published turns and distinct PCM on the enriched human panels."""
from collections import Counter,defaultdict
from hashlib import sha1,sha256
from pathlib import Path
import wave
from screen import HERE,OUT,CACHE,exclude,read,digest,write_fixed
from release_membership import BLOBS

def run():
    src=read(CACHE/"CAP.json");mp=read(CACHE/"dict_charades_mapping.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    published=defaultdict(dict)
    for kind,identity in BLOBS.items():
        p=CACHE/("charades_"+kind+"_ref.json");blob=p.read_bytes()
        assert sha1(b"blob "+str(len(blob)).encode()+b"\0"+blob).hexdigest()==identity
        upstream=read(p);names={r["id"]:r["name"] for r in upstream["images"]}
        for r in upstream["annotations"]:
            vid,num=names[r["image_id"]].split("_")
            key=(vid,int(num)-1)
            assert kind not in published[key];published[key][kind]=r["caption"]
    used=set(exclude());files=[];panels={}
    for label,screen,packets,field in (
        ("multi_screen",HERE/"screen.json",HERE/"packets.json","packets"),
        ("local",OUT/"local_reference/selection.json",OUT/"local_reference/packets.json","rows"),
        ("targeted",OUT/"local_reference/targeted/selection.json",OUT/"local_reference/targeted/packets.json","rows")):
        f=read(screen);prior=f["excluded"];bank=read(packets)[field];assert set(bank)==set(f["cases"])
        ids={r["video"] for r in f["cases"].values()};assert not ids&used and len(used)==prior and len(ids)==len(bank)
        used.update(ids);lookup={}
        for k,r in f["cases"].items():
            vid=r["video"];release=r["release"];q=r["turn"];assert mp[vid]==release
            history=src[release];assert bank[k]==[[z["question"],z["answer"]] for z in history[:q]]+[[history[q]["question"]]]
            parts=published.get((release,q),{})
            assert all(val==history[q]["answer"] for val in parts.values())
            lookup[vid]=dict(turn=q,release=release,listed=sorted(parts))
        panels[label]=lookup;files.extend((screen,packets))
    evaluated=read(HERE/"frozen.json")["cases"];panels["multi_evaluated"]={r["video"]:panels["multi_screen"][r["video"]] for r in evaluated.values()}
    native=read(OUT/"native_multitopic/frozen.json")["plan"];assert set(native)==set(evaluated)
    for k,r in native.items():assert r["video"]==evaluated[k]["video"] and r["donor"] in panels["multi_evaluated"]
    files.extend((HERE/"frozen.json",OUT/"native_multitopic/frozen.json",OUT/"source_overlap.json"))
    earlier=read(OUT/"source_overlap.json")["avsd"];sigs={};sizes={}
    for n in (*earlier["media"],"human_multitopic/media.json"):
        p=OUT/n;files.append(p);rs=read(p)["clips"];assert len({r["video"] for r in rs})==len(rs)
        if n=="human_multitopic/media.json":assert {r["video"] for r in rs}==set(panels["multi_evaluated"])
        for r in rs:
            wav=Path(r["path"]);assert r["status"]=="decoded" and digest(wav)==r["wav_sha256"]
            with wave.open(str(wav)) as f:
                assert f.getnframes()==r["samples"] and (f.getsampwidth(),f.getnchannels(),f.getframerate())==(2,1,16000)
                sig=sha256(f.readframes(r["samples"])).hexdigest()
            assert sig not in sigs,(n,r["video"],sigs.get(sig))
            sigs[sig]=r["video"]
        sizes[n]=len(rs)
    assert len(sigs)==earlier["unique_decoded_pcm"]+len(evaluated)
    counts={name:dict(Counter("+".join(r["listed"]) or "unlisted" for r in rows.values())) for name,rows in panels.items()}
    result=dict(inputs={str(p):digest(p) for p in files+[Path(__file__),CACHE/"CAP.json",CACHE/"dict_charades_mapping.json"]},
        public_blobs=BLOBS,project_exposed_before_screens=len(exclude()),unique_ids_after_screens=len(used),panels=panels,public_turn_membership=counts,
        unique_pcm=len(sigs),media_counts=sizes,native_prompt_target_keys_reused=len(native),
        note="Audio reuse across algorithms on the same source remains paired. This check detects identical PCM, not near duplicates. Public reference membership is turn specific; unlisted does not imply training or pretraining status. Model pretraining exposure is unknown.")
    write_fixed(HERE/"holdout.json",result);print(counts,len(sigs))
if __name__=="__main__":run()

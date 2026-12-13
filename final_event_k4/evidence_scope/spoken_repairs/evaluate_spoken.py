"""Replay genuine human repair requests with, and without, access to the preceding 24 seconds."""
import hashlib
import io
import json
import os
import sys
import time
import wave
from pathlib import Path

from intake_meetings import CACHE, HERE, read, sha, fixed
from acoustic import features, old
import torch

ARMS=("request","last_transcript","full_transcript","asr_matched","asr_shifted","matched","shifted")
TASK=("Answer a meeting participant's request to repeat or confirm what was just said. "
      "Restate the specific prior words or idea briefly. If you cannot tell what was said, say so.")


def query(arm,r):
    parts=[TASK]
    if arm in ("last_transcript","full_transcript"):
        hist=r["history"] if arm=="full_transcript" else r["history"][-1:]
        parts.append("Earlier speech:\n"+"\n".join(x["speaker"]+": "+x["text"] for x in hist))
    if arm in ("asr_matched","asr_shifted"):
        parts.append("Earlier speech:\n"+r[arm])
    parts.append("Listener's request: "+r["question"])
    return "\n".join(parts)


def text_embedding(reader,model,prompt):
    if model!="voxtral":
        return reader.template(prompt,with_audio=False)
    batch=reader.proc.apply_chat_template([dict(role="user",content=[dict(type="text",text=prompt)])])
    ids=batch.input_ids[0].to(reader.device)
    assert not (ids==reader.base.config.audio_token_id).any()
    return reader.m.embed(ids)


def respond(reader,model,arm,r,blob=None):
    prompt=query(arm,r)
    if blob is None:
        emb=text_embedding(reader,model,prompt)
    else:
        f,chunks=features(reader,model,blob);assert chunks==1
        left,right=reader.template(prompt)
        emb=torch.cat((left,f.to(reader.dtype),right))
    lm=reader.m.lm
    native=reader.m.base if model=="qwen" else reader.base
    tok=reader.m.proc.tokenizer if model=="qwen" else reader.proc.tokenizer
    eos=native.generation_config.eos_token_id
    if eos is None:eos=lm.generation_config.eos_token_id
    assert eos is not None and emb.ndim==2
    ids=lm.generate(inputs_embeds=emb[None],attention_mask=torch.ones((1,len(emb)),device=emb.device,dtype=torch.long),
                    do_sample=False,num_beams=1,max_new_tokens=48,use_cache=True,eos_token_id=eos,
                    pad_token_id=eos[0] if isinstance(eos,(list,tuple)) else eos)
    return tok.decode(ids[0],skip_special_tokens=True).strip()


@torch.inference_mode()
def main(model):
    catalog=read(HERE/"windows.json")
    assert catalog["audit_sha"]==sha(HERE/"review.csv") and catalog["annotation_sha"]==sha(CACHE/"original.zip")
    from after_job import wait
    assert wait("evidence-spoken-asr",HERE.parents[1]/"tmp/evidence-spoken-asr.exit")==0
    asr=read(HERE/"asr.json")
    assert asr["config"]["windows_sha"]==sha(HERE/"windows.json")
    for r in catalog["cases"]:
        for kind,clip in r["wave"].items():
            matches=[v for v in asr["rows"] if (v["key"],v["kind"],v["sha256"])==(r["key"],kind,clip["sha256"])]
            assert len(matches)==1
            r["asr_"+kind]=matches[0]["text"]
    stamp=hashlib.sha256((sha(HERE/"windows.json")+sha(HERE/"asr.json")+sha(Path(__file__))).encode()).hexdigest()
    dest=CACHE/"scores"/stamp/model;dest.mkdir(exist_ok=True,parents=True)
    old.configure()
    reader=old.get_model(model)
    practice=dict(question="What did you say?",history=[dict(speaker="A",text="Hello.")])
    with io.BytesIO() as b:
        with wave.open(b,"wb") as w:
            w.setparams((1,2,16000,16000,"NONE","not compressed"));w.writeframes(bytes(32000))
        warm=b.getvalue()
    for arm in ("matched","request","full_transcript"):
        respond(reader,model,arm,practice,warm if arm=="matched" else None)
    results=[]
    for i,r in enumerate(catalog["cases"]):
        p=dest/(r["key"]+".json")
        if not p.exists():
            order=ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]
            if (i//len(ARMS))%2:order=order[::-1]
            answers=[]
            for arm in order:
                blob=None
                if arm in r["wave"]:
                    clip=r["wave"][arm];blob=Path(clip["path"]).read_bytes()
                    assert hashlib.sha256(blob).hexdigest()==clip["sha256"]
                if hasattr(reader.template,"cache_clear"):reader.template.cache_clear()
                torch.cuda.synchronize();start=time.perf_counter_ns()
                reply=respond(reader,model,arm,r,blob)
                torch.cuda.synchronize();ms=(time.perf_counter_ns()-start)/1e6
                answers.append(dict(arm=arm,reply=reply,ms=ms,audio_reads=int(blob is not None)))
            obj=dict(key=r["key"],stamp=stamp,device=os.environ["CUDA_VISIBLE_DEVICES"],answers=answers)
            part=p.with_suffix(".part");part.write_text(json.dumps(obj)+"\n");part.replace(p)
        case=read(p)
        assert case["stamp"]==stamp and case["key"]==r["key"] and {a["arm"] for a in case["answers"]}==set(ARMS)
        results.append(case)
    fixed(HERE/(model+".json"),dict(model=model,stamp=stamp,results=results))
    print(model,len(results),"spoken repair requests",flush=True)


if __name__=="__main__":
    main(sys.argv[1])

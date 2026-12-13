"""Read either the existing or newly acquired turn on the three frozen acoustic backbones."""
import hashlib
import io
import os
from pathlib import Path
import sys
import time
import wave

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
sys.path.insert(0,str(D.parent))
from intake_meetings import CACHE,sha,read,fixed
from evaluate_spoken import text_embedding
from acoustic import old,features
import torch


def padded(blob):
    with wave.open(io.BytesIO(blob)) as w:
        assert (w.getnchannels(),w.getframerate(),w.getsampwidth())==(1,16000,2)
        n=w.getnframes();data=w.readframes(n)
    if n>=16000:return blob
    b=io.BytesIO()
    with wave.open(b,"wb") as w:
        w.setparams((1,2,16000,16000,"NONE","not compressed"))
        w.writeframes(data+bytes(2*(16000-n)))
    return b.getvalue()


def respond(reader,model,prompt,blob):
    if blob is None:
        emb=text_embedding(reader,model,prompt);chunks=0
    else:
        f,chunks=features(reader,model,padded(blob))
        left,right=reader.template(prompt)
        emb=torch.cat([left,f.to(reader.dtype),right])
    lm=reader.m.lm
    native=reader.m.base if model=="qwen" else reader.base
    tok=reader.m.proc.tokenizer if model=="qwen" else reader.proc.tokenizer
    eos=native.generation_config.eos_token_id
    if eos is None:eos=lm.generation_config.eos_token_id
    assert eos is not None
    ids=lm.generate(inputs_embeds=emb[None],attention_mask=torch.ones((1,len(emb)),device=emb.device,dtype=torch.long),
                    do_sample=False,num_beams=1,max_new_tokens=48,use_cache=True,eos_token_id=eos,
                    pad_token_id=eos[0] if isinstance(eos,(tuple,list)) else eos)
    return tok.decode(ids[0],skip_special_tokens=True).strip(),chunks


@torch.inference_mode()
def run(model):
    media=read(D/"pcm_media.json");gold=read(D/"transfer_results.json")
    assert media["stamp"]==sha(D/"transfer_results.json")
    src={r["key"]:r for r in read(D/"transfer_sample.json")["rows"]}
    assert {r["key"] for r in media["cases"]}==gold["rows"].keys()
    stamp=hashlib.sha256((sha(D/"pcm_media.json")+sha(D/"transfer_sample.json")+sha(D/"PCM.md")+sha(Path(__file__))).encode()).hexdigest()
    dest=CACHE/"clarification_scores"/stamp/model;dest.mkdir(parents=True,exist_ok=True)
    old.configure();reader=old.get_model(model);answers=[]
    practice=Path(media["cases"][0]["wave"]["previous"]["path"]).read_bytes()
    for blob in (practice,None):respond(reader,model,"What did the speaker mean?",blob)
    arms=("prefix","previous","actual","shifted")
    for i,r in enumerate(media["cases"]):
        p=dest/(r["key"]+".json");s=src[r["key"]]
        if not p.exists():
            prompt=("A listener asked for clarification in a meeting. Give the specific thing they meant to identify, "
                    "the intended meaning, or the words they wanted repeated. Use the meeting evidence and any speech "
                    "in the clip. If the evidence is insufficient, say so.\nEarlier conversation:\n"+
                    "\n".join(x["speaker"]+": "+x["text"] for x in s["prior"])+
                    "\nListener's original question: "+r["question"]+"\nAnswer briefly.")
            order=arms[i%4:]+arms[:i%4]
            if (i//4)%2:order=order[::-1]
            cells=[]
            for arm in order:
                c=r["wave"].get(arm)
                blob=Path(c["path"]).read_bytes() if c else None
                if blob is not None:assert hashlib.sha256(blob).hexdigest()==c["sha256"]
                if hasattr(reader.template,"cache_clear"):reader.template.cache_clear()
                torch.cuda.synchronize();tic=time.perf_counter_ns()
                reply,chunks=respond(reader,model,prompt,blob)
                torch.cuda.synchronize();elapsed=(time.perf_counter_ns()-tic)/1e6
                cells.append(dict(arm=arm,reply=reply,ms=elapsed,reads=int(blob is not None),bytes=len(blob or b""),blocks=chunks))
            fixed(p,dict(stamp=stamp,key=r["key"],device=os.environ["CUDA_VISIBLE_DEVICES"],answers=cells))
        v=read(p);assert v["stamp"]==stamp and {x["arm"] for x in v["answers"]}==set(arms)
        answers.append(v)
    fixed(D/f"pcm_{model}.json",dict(stamp=stamp,model=model,results=answers))
    print(model,len(answers),flush=True)


if __name__=="__main__":run(sys.argv[1])

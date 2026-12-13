"""Draft independent history and follow-up utterances in batches, blind to acoustic outcomes."""
import hashlib
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

D=Path("final_event_k4/evidence_scope/order_control")
STYLES=("two friends checking what they heard","a field recordist and a colleague",
        "two people annotating a recording","an editor comparing notes with a listener",
        "two classmates listening closely","someone double-checking a phone recording")


def history_prompt(b,i):
    a,c,third=b["terms"]
    return (f"Write a short, ordinary exchange between {STYLES[i%len(STYLES)]}. One asks about one short recording; "
            f"the listener's replies establish that these three things were audible: {a}, {c}, {third}. "
            "Use any natural structure, with 2 to 4 exchanges. Resolve what was heard but leave all acoustic properties "
            "and timing unknown. Do not invent a location, source, exact words, relative prominence, simultaneity or ordering. "
            f"By the last exchange both {a} and {c} should be live options in the conversation. "
            "Write only the actual dialogue on alternating lines headed Q: or A:. End on an answer. No introduction or notes.")


def parse_history(raw):
    lines=[s.strip() for s in raw.strip().splitlines() if s.strip()]
    if not 4<=len(lines)<=8 or len(lines)%2:return None
    clean=[]
    for i,s in enumerate(lines):
        matched=re.fullmatch(r"\s*\*{0,2}"+("Q" if i%2==0 else "A")+r"\*{0,2}\s*:\s*\*{0,2}(.+?)\s*",s,re.I)
        if not matched:return None
        clean.append(matched[1].strip())
    return [clean[j:j+2] for j in range(0,len(clean),2)]


def question_prompt(b,history,kind):
    prefix="\n".join(f"Q: {q}\nA: {a}" for q,a in history)
    focus=b["terms"][b["focus"]]
    if kind=="equivalent":
        task=(f"Confirm whether {focus} was audible anywhere." if b["positive"] else
              f"Ask whether {focus} was absent throughout. Use an affirmative grammatical form asking about absence, so yes means absent.")
    elif kind=="order":
        task=(f"Ask whether {b['left']} is heard for the very first time before {b['right']} is first heard. "
              "Make the direction of the comparison unambiguous. Both sounds were present. Nobody has established their order.")
    else:
        task=(f"The questioner wants to know whether one of these two sounds ({b['left']}, {b['right']}) started before "
              "the other, but uses a conversational reference that accidentally leaves which one they mean unclear. "
              "Either of those two should be a plausible target; don't give their names or explain the ambiguity.")
    return (prefix+"\nWrite ONE short natural English yes/no follow-up for the questioner. "+task+
            " It continues exactly the exchange above. Output just the utterance on one line, without quotes, a speaker label, an answer, or commentary.")


def parse_question(raw):
    line=raw.strip().splitlines()
    if len(line)!=1:return None
    utterance=re.sub(r"^Q\s*:\s*","",line[0]).strip().strip('"“”')
    return utterance if utterance.endswith("?") else None


def main():
    directory=D.parent.parent/"cache/evidence_scope/text/phi4"
    tok=AutoTokenizer.from_pretrained(directory,local_files_only=True);tok.padding_side="left"
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    net=AutoModelForCausalLM.from_pretrained(directory,local_files_only=True,torch_dtype=torch.bfloat16,device_map={"":0}).eval()
    def generate(prompts,n,seed):
        req=[tok.apply_chat_template([dict(role="system",content="You are a dialogue writer. Follow the requested format precisely."),
                                      dict(role="user",content=s)],tokenize=False,add_generation_prompt=True) for s in prompts]
        x=tok(req,return_tensors="pt",add_special_tokens=False,padding=True).to("cuda")
        torch.manual_seed(seed)
        out=net.generate(**x,do_sample=True,temperature=.77,top_p=.92,max_new_tokens=n,pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:,x.input_ids.shape[1]:],skip_special_tokens=True)
    docs=json.loads((D/"briefs.json").read_text())
    jobs=[(i,b,n) for i,b in enumerate(docs) for n in range(2)]
    stamp=hashlib.sha256(Path(__file__).read_bytes()+(D/"briefs.json").read_bytes()+
                         (D.parent/"judge_weights.json").read_bytes()).hexdigest()
    cache=D.parent.parent/"cache/evidence_scope/order/authorship"/stamp;cache.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(jobs),6):
        stage=cache/(str(start)+".json")
        if stage.exists():continue
        chunk=jobs[start:start+6];seed=473773+start
        prompt=[history_prompt(b,i+3*n) for i,b,n in chunk]
        raw=generate(prompt,180,seed)
        records=[dict(id=b["id"],candidate=n,history_request=p,raw_history=s,history=parse_history(s),utterances={})
                 for (_,b,n),p,s in zip(chunk,prompt,raw,strict=True)]
        valid=[i for i,r in enumerate(records) if r["history"]]
        for step,kind in enumerate(("equivalent","order","ambiguous"),1):
            req=[question_prompt(chunk[j][1],records[j]["history"],kind) for j in valid]
            for j,question,reply in zip(valid,req,generate(req,55,seed+300*step) if req else [],strict=True):
                records[j]["utterances"][kind]=dict(prompt=question,raw=reply,text=parse_question(reply))
        temp=stage.with_suffix(".part");temp.write_text(json.dumps(records,indent=2,ensure_ascii=False)+"\n");temp.replace(stage)
    all_rows=[r for i in range(0,len(jobs),6) for r in json.loads((cache/(str(i)+".json")).read_text())]
    assert len(all_rows)==len(jobs)
    bank={}
    for r in all_rows:
        entry=bank.setdefault(r["id"],dict(author="microsoft/phi-4",stamp=stamp,completions=[],raw=[]))
        assert r["candidate"]==len(entry["raw"])
        entry["completions"].append(r)
        obj=dict(history=r["history"],**{k:v["text"] for k,v in r["utterances"].items()})
        entry["raw"].append(json.dumps(obj,ensure_ascii=False))
    (D/"phrase_drafts.json").write_text(json.dumps(bank,indent=2,ensure_ascii=False)+"\n")
    print(len(all_rows),"proposals using separately authored utterances",flush=True)

if __name__=="__main__":
    with torch.inference_mode():main()

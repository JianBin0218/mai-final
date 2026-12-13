"""Answer-blind evidence certification by Phi-4. Store verbatim witnesses and counterexamples."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from intake import OUT, CACHE


RUBRIC = """Two humans discussed a household video. You get their previous exchanges and a final question, never the final answer. Treat their previous replies as statements, including any uncertainty. No guessing about how the video probably looks or sounds. Classify the last question in context.

domain AUDIO: the requested fact concerns sounds, speech, music, or silence and could be checked from audio plus context. VISUAL: physical appearance/action/counting people on screen or attribution requiring vision (possibly also sound). OTHER: subjective evaluations, intentions or requests outside either modality. A turn can be VISUAL or OTHER even if it says 'sounds like'.
route REUSE: an earlier reply explicitly establishes what the final answer should be. Supply a literal substring from that reply as evidence and the recoverable answer. The question by itself proves nothing. Hearing footsteps doesn't tell you their tempo. Seeing a vacuum in use does not establish that it was audible. 'I hear nothing else' can RULE OUT a sound.
DETAIL: previously identified subject, but a new property or scope. State what could vary while every prior reply remained true and change the final answer.
NEW: newly introduced subject. State the missing observation.
UNCLEAR: two materially different referents or readings of the last utterance remain plausible even to a cooperative listener. Name BOTH possibilities. Uncertainty about the correct answer is not ambiguity of the question.
ref: earliest row of history identifying the particular prior referent, or 0 if new/unclear. fact: row that establishes the answer, 0 unless REUSE. form: BINARY for a yes/no judgement or OPEN for a description, number, alternatives, identity or quoted words. 'Can you tell what color it is?' requests a color, hence OPEN.

Output exactly one compact JSON object, no markup. Fields: domain, route, ref, fact, form, quote, evidence, answer, reason. evidence is a list of objects with row and quote. Include every prior answer needed for a joint inference. Use an empty list outside REUSE. quote and answer must be empty strings unless REUSE. For REUSE quote must be copied from a previous human ANSWER, not from its question; explain why it determines the requested fact. For DETAIL, NEW and UNCLEAR the reason must give the missing observation, possible contrast, or alternative interpretations. No final answer is available to you."""


def parse(response, history):
    text = response[response.find("{"):]
    try:
        a, _ = json.JSONDecoder().raw_decode(text)
        assert a["domain"] in ("AUDIO","VISUAL","OTHER")
        assert a["route"] in ("REUSE","DETAIL","NEW","UNCLEAR") and a["form"] in ("BINARY","OPEN")
        assert isinstance(a["ref"],int) and isinstance(a["fact"],int)
        assert 0<=a["ref"]<=len(history) and 0<=a["fact"]<=len(history)
        assert isinstance(a["reason"],str) and a["reason"].strip()
        if a["route"]=="REUSE":
            assert a["fact"]>0 and a["ref"]>0 and a["answer"].strip()
            assert isinstance(a["evidence"], list) and 1 <= len(a["evidence"]) <= len(history)
            used=set()
            for e in a["evidence"]:
                j=e["row"]
                assert isinstance(j,int) and 1<=j<=len(history) and j not in used
                assert e["quote"].strip() and e["quote"].strip().casefold() in history[j-1]["answer"].casefold()
                used.add(j)
            assert a["fact"] in used
            assert a["quote"].strip() and a["quote"].strip().casefold() in history[a["fact"]-1]["answer"].casefold()
        else:
            assert a["fact"]==0 and a["quote"]=="" and a["answer"]=="" and a["evidence"]==[]
            assert (a["ref"]>0)==(a["route"]=="DETAIL")
        return a
    except (AssertionError,ValueError,TypeError,KeyError,AttributeError):
        return None


def format_case(history, q):
    prefix="\n".join(f"{i}. Q: {t['question']}\n   A: {t['answer']}" for i,t in enumerate(history,1))
    return "History:\n"+prefix+"\nLast human question: "+q


def main(split):
    torch.set_num_threads(2)
    repo=CACHE.parent/"text/phi4"
    tok=AutoTokenizer.from_pretrained(repo,local_files_only=True)
    tok.padding_side="left"
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    lm=AutoModelForCausalLM.from_pretrained(repo,local_files_only=True,torch_dtype=torch.bfloat16,device_map={"":0}).eval()
    inputs=json.loads((OUT/"sample.json").read_text())["samples"]
    items=[r for r in inputs if r["split"]==split]
    dialogs=json.loads((CACHE/"CAP.json").read_text())
    stamp=sha256(Path(__file__).read_bytes()+(OUT/"sample.json").read_bytes()+(OUT/"judge_weights.json").read_bytes()).hexdigest()
    dest=CACHE.parent/"witness"/stamp;dest.mkdir(parents=True,exist_ok=True)
    def render(case, correction=False):
        prompt=case+("\nValidate the field names, numerical indices and verbatim quote. Return one valid JSON object." if correction else "")
        return tok.apply_chat_template([dict(role="system",content=RUBRIC),dict(role="user",content=prompt)],
                                        tokenize=False,add_generation_prompt=True)
    def generate(prompts):
        x=tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            seq=lm.generate(**x,do_sample=False,num_beams=1,max_new_tokens=184,pad_token_id=tok.pad_token_id)
        return tok.batch_decode(seq[:,x.input_ids.shape[1]:],skip_special_tokens=True)
    pending=[r for r in items if not (dest/(r["key"]+".json")).exists()]
    for i in range(0,len(pending),5):
        group=pending[i:i+5]
        histories=[dialogs[r["release_id"]][:r["turn"]] for r in group]
        cases=[format_case(h,dialogs[r["release_id"]][r["turn"]]["question"]) for h,r in zip(histories,group)]
        prompts=[render(c) for c in cases]
        replies=generate(prompts)
        for row,h,case,prompt,raw in zip(group,histories,cases,prompts,replies,strict=True):
            attempts=[raw];label=parse(raw,h)
            if label is None:
                attempts.extend(generate([render(case,True)]));label=parse(attempts[-1],h)
            result=dict(key=row["key"],labels=label,attempts=attempts,input_sha256=sha256(prompt.encode()).hexdigest())
            path=dest/(row["key"]+".json");part=path.with_suffix(".part")
            part.write_text(json.dumps(result,ensure_ascii=False)+"\n");part.replace(path)
    rows=[json.loads((dest/(r["key"]+".json")).read_text()) for r in items]
    (OUT/("witness_"+split+".json")).write_text(json.dumps(dict(source=stamp,device=os.environ["CUDA_VISIBLE_DEVICES"],
                                                  rows=rows),indent=2,ensure_ascii=False)+"\n")
    print(split,len(rows),"items,",sum(r["labels"] is not None for r in rows),"valid witness records",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("split",choices=["dev","test"])
    main(parser.parse_args().split)


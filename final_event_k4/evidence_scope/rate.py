"""Rate each field separately with counterbalanced response labels and a held-out blind prefix."""
import argparse
import hashlib
import json
import os
import string
from pathlib import Path

import torch
from transformers import AutoProcessor, Gemma3nForConditionalGeneration
from intake import CACHE, OUT

DOMAIN = [
    ("AUDIO", "Listening to the soundtrack and reading this dialogue can establish the requested audible fact (noise, speech, music, silence)."),
    ("VISUAL", "Requires sight, or vision plus sound: e.g. a physical action, appearance, visible source or on-screen person count."),
    ("OTHER", "An opinion, intention, unobservable cause, or ill-posed non-factual request.")]
ROUTE = [
    ("REUSE", "An earlier reply already supplies enough evidence to answer this exact question, possibly by negation or paraphrase."),
    ("DETAIL", "A specific previously discussed object, person, or sound is at issue, but the requested detail is new."),
    ("NEW", "This is about a newly introduced subject or event whose answer needs new evidence."),
    ("UNCLEAR", "The question leaves two plausible, materially different referents or interpretations even after reading the history.")]
FORM = [("BINARY", "Requests a yes/no judgement."), ("OPEN", "Requests a description, identity, time, number, or choice between alternatives.")]


class Rater:
    def __init__(self):
        path = OUT.parent / "cache/panel/gemma3n"
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.proc.tokenizer.padding_side = "left"
        self.net = Gemma3nForConditionalGeneration.from_pretrained(
            path, local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16).eval()
        self.ids = {}
        for char in string.ascii_uppercase:
            token = self.proc.tokenizer.encode(char, add_special_tokens=False)
            assert len(token) == 1
            self.ids[char] = token[0]

    @torch.inference_mode()
    def choose(self, cases, options, request):
        prompts = []
        labels = string.ascii_uppercase[:len(options)]
        # A cyclic relabeling prevents one favored letter from always selecting the same meaning.
        for rotation in range(len(options)):
            ordered = options[rotation:] + options[:rotation]
            menu = "\n".join(f"{ch}. {meaning}" for ch, (_, meaning) in zip(labels, ordered))
            for case in cases:
                body = (f"You are annotating questions that real humans asked about short videos.\n{case}\n"
                        f"{request}\n{menu}\nRespond with one option letter only.")
                prompts.append(self.proc.apply_chat_template([dict(role="user", content=[dict(type="text", text=body)])],
                                                             tokenize=False, add_generation_prompt=True))
        scores = torch.zeros(len(cases), len(options))
        for i in range(0, len(prompts), 6):
            x = self.proc.tokenizer(prompts[i:i+6], return_tensors="pt", padding=True,
                                    add_special_tokens=False).to("cuda")
            pred = self.net(**x, use_cache=False, logits_to_keep=1).logits[:, -1, [self.ids[c] for c in labels]].float().log_softmax(-1).cpu()
            for j, row in enumerate(pred, i):
                rotation, sample = divmod(j, len(cases))
                scores[sample] += row.roll(rotation)
        scores = (scores / len(options)).softmax(-1)
        return [(options[row.argmax().item()][0], row.tolist()) for row in scores]

    @torch.inference_mode()
    def index(self, case, n, purpose):
        rows = [(i, f"History row {i}") for i in range(1,n+1)]
        if n == 1:
            return 1
        # Row IDs are already numbered; use a single ordered index read here.
        body = f"{case}\n{purpose} Return only its row number (1 to {n})."
        prompt = self.proc.apply_chat_template([dict(role="user", content=[dict(type="text", text=body)])],
                                              tokenize=False, add_generation_prompt=True)
        x = self.proc.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        ids = [self.proc.tokenizer.encode(str(i), add_special_tokens=False) for i, _ in rows]
        assert all(len(a) == 1 for a in ids)
        logits = self.net(**x, use_cache=False, logits_to_keep=1).logits[0, -1, [a[0] for a in ids]]
        return int(logits.argmax())+1


def main(split):
    sample = json.loads((OUT / "sample.json").read_text())["samples"]
    items = [r for r in sample if r["split"] == split]
    dialog = json.loads((CACHE / "CAP.json").read_text())
    rater = Rater()
    stamp = hashlib.sha256(Path(__file__).read_bytes() + (OUT/"sample.json").read_bytes()).hexdigest()
    dest = CACHE.parent / "ratings" / stamp
    dest.mkdir(parents=True, exist_ok=True)
    todo = [r for r in items if not (dest/(r["key"]+".json")).exists()]
    for i in range(0,len(todo),6):
        group = todo[i:i+6]
        cases = []
        for r in group:
            turns = dialog[r["release_id"]]
            history = "\n".join(f"{j}. {t['question']}?  Answer: {t['answer']}" for j,t in enumerate(turns[:r["turn"]],1))
            cases.append("Past conversation:\n"+history+"\nCurrent question: "+turns[r["turn"]]["question"]+"?")
        domains = rater.choose(cases, DOMAIN, "Which kind of information does the CURRENT question ask for? Use its meaning in context. 'Sounds like' can be figurative.")
        routes = rater.choose(cases, ROUTE, "What is the status of the CURRENT question given the prior actual replies? Mentioning a topic does not settle its properties. Ordinary resolvable pronouns are not ambiguous.")
        forms = rater.choose(cases, FORM, "What form of answer does the CURRENT question request?")
        for r,case,domain,route,form in zip(group,cases,domains,routes,forms,strict=True):
            ref = 0 if route[0] in ("UNCLEAR","NEW") else rater.index(case,r["turn"],"Which earliest turn introduced the particular thing asked about?")
            fact = rater.index(case,r["turn"],"Which single prior reply gives the strongest explicit evidence answering the current question?") if route[0]=="REUSE" else 0
            row=dict(key=r["key"],labels=dict(domain=domain[0],route=route[0],ref=ref,fact=fact,form=form[0]),
                     probabilities=dict(domain=domain[1], route=route[1], form=form[1]),
                     input_sha256=hashlib.sha256(case.encode()).hexdigest())
            path=dest/(r["key"]+".json");part=path.with_suffix(".part")
            part.write_text(json.dumps(row)+"\n");part.replace(path)
    rows=[json.loads((dest/(r["key"]+".json")).read_text()) for r in items]
    (OUT/("gemma_labels_"+split+".json")).write_text(json.dumps(dict(
        source=stamp,physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],rows=rows),indent=2)+"\n")
    print(split,len(rows),"independent structured ratings",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("split",choices=["dev","test"])
    main(p.parse_args().split)


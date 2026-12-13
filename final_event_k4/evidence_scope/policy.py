"""Retrieve one candidate fact, test if its answer supplies the requested property, and check a masked reply."""
import json
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from intake import CACHE, OUT


class EvidencePolicy:
    def __init__(self):
        model = OUT.parent / "cache/panel/llama"
        self.tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.tok.padding_side = "left"
        self.tok.pad_token = self.tok.eos_token
        self.net = AutoModelForCausalLM.from_pretrained(model, local_files_only=True,
                           torch_dtype=torch.bfloat16, device_map={"": 0}).eval()

    def probabilities(self, prompts, choices):
        rendered = [self.tok.apply_chat_template([{"role": "user", "content": p}],
                            tokenize=False, add_generation_prompt=True) for p in prompts]
        x = self.tok(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        ids = [self.tok.encode(c, add_special_tokens=False) for c in choices]
        assert all(len(i) == 1 for i in ids)
        with torch.inference_mode():
            logits = self.net(**x, use_cache=False).logits[:, -1, [i[0] for i in ids]].float()
        return logits.softmax(-1).tolist()

    def assess(self, history, query):
        if not history:
            return dict(ref=0, support=0., masked=0., ambiguous=0., relation=0., none=1.)
        options = list("123456789")[:len(history)]
        assert len(options) == len(history)
        prefix = "\n".join(f"{j}. Q: {q}\n   A: {a}" for j, (q, a) in zip(options, history))
        request = ("Which earlier exchange, if any, contains the most relevant information about the specific "
                   "event or object in the last question? An answer can introduce a sound by itself. "
                   "Choose its row number. Choose N if the subject is new. Choose U only if the last "
                   "question could mean two different recently mentioned things and more information is needed. "
                   "Output one character.\n\n" + prefix + "\nLast question: " + query)
        probs = self.probabilities([request], options + ["N", "U"])[0]
        k = max(range(len(history)), key=lambda i: probs[i])
        previous, answer = history[k]
        task = ("Is the information in the earlier reply sufficient to answer the new question on its own? "
                "Answer Y only if a listener can recover a definite answer from that stated reply; "
                "answer N if a fresh observation is needed. A shared topic or a guess is insufficient. "
                "Example: 'I hear a bell' establishes a bell was audible, but does not say it rang twice, "
                "was loud, or was the last sound. 'I hear only wind' also establishes no bell was audible. "
                "An unanswered question provides no observation. Output only Y or N.\n")
        def cue(a):
            return task + f"Earlier question: {previous}\nEarlier reply: {a}\nNew question: {query}\nSufficient?"
        real, masked = self.probabilities([cue(answer), cue("[answer unavailable]")], ["Y", "N"])
        return dict(ref=k+1, support=real[0], masked=masked[0], ambiguous=probs[-1],
                    relation=probs[k], none=probs[-2])

    def short_answer(self, pair, query):
        q, a = pair
        prompt = (f"Earlier question: {q}\nEarlier answer: {a}\nCurrent question: {query}\n"
                  "Answer the current question from the earlier exchange in one short phrase. "
                  "If it is a yes/no question, start with Yes or No.")
        x = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                         return_tensors="pt").to("cuda")
        with torch.inference_mode():
            ids = self.net.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=24,
                                    pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(ids[0, x.shape[1]:], skip_special_tokens=True).strip()


def development():
    samples = json.loads((OUT / "sample.json").read_text())["samples"]
    dialogs = json.loads((CACHE / "CAP.json").read_text())
    policy = EvidencePolicy()
    result = []
    for r in samples:
        if r["split"] != "dev":
            continue
        previous = dialogs[r["release_id"]][:r["turn"]]
        history = [(p["question"], p["answer"]) for p in previous]
        query = dialogs[r["release_id"]][r["turn"]]["question"]
        torch.cuda.synchronize()
        start = time.perf_counter()
        info = policy.assess(history, query)
        torch.cuda.synchronize()
        result.append(dict(key=r["key"], ms=1000*(time.perf_counter()-start), **info))
    (OUT / "policy_dev.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Assessed", len(result), "development turns; no target answers or held-out predictions.", flush=True)


if __name__ == "__main__":
    development()


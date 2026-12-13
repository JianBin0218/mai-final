"""Retrieve stated facts and verify sufficiency separately from topic similarity."""
import json
from pathlib import Path
import re
import sys
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoModelForSeq2SeqLM, AutoTokenizer
from intake import CACHE, OUT


class FactReader:
    def __init__(self, device):
        root = CACHE.parent / "text"
        self.device = device
        self.rank_tok = AutoTokenizer.from_pretrained(root/"qnli", local_files_only=True)
        self.ranker = AutoModelForSequenceClassification.from_pretrained(root/"qnli", local_files_only=True).to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(root/"flan", local_files_only=True)
        self.gen = AutoModelForSeq2SeqLM.from_pretrained(root/"flan", local_files_only=True).to(device).eval()
        self.yes_no = [self.tok.encode(x, add_special_tokens=False)[0] for x in ("yes","no")]
        assert self.yes_no[0] != self.yes_no[1]

    def rank(self, question, contexts):
        batch = self.rank_tok([question]*len(contexts), contexts, padding=True, truncation=True,
                              max_length=384, return_tensors="pt").to(self.device)
        return self.ranker(**batch).logits[:,0].float().sigmoid().tolist()

    def verifies(self, prompts):
        x = self.tok(prompts, padding=True, truncation=True, max_length=768, return_tensors="pt").to(self.device)
        initial = torch.full((len(prompts),1), self.gen.config.decoder_start_token_id, device=self.device)
        z = self.gen(**x, decoder_input_ids=initial).logits[:,0,self.yes_no].float()
        return z.softmax(1)[:,0].tolist()

    @torch.inference_mode()
    def assess(self, history, question):
        if not history:
            return dict(ref=0, candidates=[], ambiguous=0., ranking=[])
        def statement(pair):
            q, a = pair
            return f"Question: {q}? Answer: {a}."
        texts = [s for q,a in history for s in (a, statement((q,a)), statement((q,"answer missing")))]
        values = self.rank(question, texts)
        scores = []
        for i in range(len(history)):
            plain, actual, masked = values[3*i:3*i+3]
            scores.append(.55*plain + .45*actual - .15*masked)
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:2]
        requests = []
        for i in top:
            previous, answer = history[i]
            for reply in (answer, "No reply was recorded."):
                requests.append("Can the current question be answered using only the given earlier reply? "
                     "Answer yes if the reply provides the requested fact. A shared subject alone is insufficient. "
                     "Answer no if new information is required.\n"
                     f"Earlier question: {previous}?\nEarlier reply: {reply}\nCurrent question: {question}?\nAnswer yes or no.")
        if len(top)==2:
            for masked in (False,True):
                excerpts=[statement((history[k][0],"No reply was recorded." if masked else history[k][1])) for k in sorted(top)]
                requests.append("Do these two earlier replies together establish a definite answer to the new question? "
                            "A mention or plausible guess does not count.\n" + "\n".join(excerpts) +
                            "\nNew question: "+question+"?\nAnswer yes or no.")
        context = "\n".join(statement(p) for p in history)
        requests.append("Does the final question contain an unresolved reference to two or more plausible different "
                    "people, objects or sounds? Answer no if the intended subject is clear even when its properties "
                    "are unknown.\nConversation:\n" + context + "\nFinal question: " + question + "?\nAnswer yes or no.")
        checked = self.verifies(requests)
        items = [dict(ref=i+1, facts=[i+1], rank=scores[i], support=checked[2*j], masked=checked[2*j+1])
                 for j,i in enumerate(top)]
        if len(top)==2:
            items.append(dict(ref=top[0]+1, facts=sorted(i+1 for i in top),rank=min(scores[i] for i in top),
                              support=checked[-3],masked=checked[-2]))
        return dict(ref=top[0]+1, candidates=items, ambiguous=checked[-1], ranking=scores)

    @torch.inference_mode()
    def answer(self, pairs, question):
        context=" ".join(f"When asked '{q}?' the listener replied '{a}'." for q,a in pairs)
        prompt = f"Answer briefly from the context. Context: {context} Question: {question}?\nAnswer:"
        x = self.tok(prompt, return_tensors="pt").to(self.device)
        ids = self.gen.generate(**x, do_sample=False, num_beams=1, max_new_tokens=24)
        return self.tok.decode(ids[0], skip_special_tokens=True).strip()


def development(device):
    torch.set_num_threads(2)
    model = FactReader(device)
    data = json.loads((CACHE/"CAP.json").read_text())
    records = json.loads((OUT/"sample.json").read_text())["samples"]
    results = []
    for item in records:
        if item["split"] != "dev":
            continue
        history = data[item["release_id"]][:item["turn"]]
        inputs = [(r["question"],r["answer"]) for r in history]
        query = data[item["release_id"]][item["turn"]]["question"]
        start = time.perf_counter()
        record = model.assess(inputs, query)
        if device=="cuda":
            torch.cuda.synchronize()
        results.append(dict(key=item["key"], ms=(time.perf_counter()-start)*1e3, **record))
    (OUT/"fact_dev.json").write_text(json.dumps(results,indent=2)+"\n")
    print("Scored",len(results),"held-in development prefixes",flush=True)


if __name__=="__main__":
    development(sys.argv[1])


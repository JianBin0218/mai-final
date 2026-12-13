"""Frozen binary readout variants for the separate human-language confirmation."""
import json
import time

import torch
from experiment import HERE, read, sealfile, sha, sources
from fact_reader import FactReader


@torch.inference_mode()
def predict(model, pairs, q):
    def log_odds(given):
        context=" ".join(f"When asked '{previous}?' the listener replied '{reply}'." for previous,reply in given)
        prompt=f"Answer briefly from the context. Context: {context} Question: {q}?\nAnswer:"
        x=model.tok(prompt,return_tensors="pt")
        start=torch.tensor([[model.gen.config.decoder_start_token_id]])
        logits=model.gen(**x,decoder_input_ids=start).logits[0,0].float()
        y,n=model.yes_no
        return float(logits[y]-logits[n])
    t=time.perf_counter_ns()
    free=model.answer(pairs,q)
    free_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns()
    observed=log_odds(pairs)
    raw_ms=(time.perf_counter_ns()-t)/1e6
    masked=[(s,"No reply was recorded.") for s,_ in pairs]
    t=time.perf_counter_ns()
    empty=log_odds(masked)
    mask_ms=(time.perf_counter_ns()-t)/1e6
    return dict(free=free,restricted="Yes" if observed>0 else "No",
                corrected="Yes" if observed-empty>0 else "No",
                masked="Yes" if empty>0 else "No",masked_free=model.answer(masked,q),
                observed=observed,empty=empty,free_ms=free_ms,raw_ms=raw_ms,mask_ms=mask_ms)


def main():
    torch.set_num_threads(2)
    samples,dialogs=sources()
    labels=read(HERE/"prefix_review.json")
    assert labels["sample_sha"]==sha(HERE/"sample.json")
    model=FactReader("cpu")
    output=[]
    for s,r in zip(samples,labels["rows"],strict=True):
        assert r["key"]==s["key"]
        if (r["domain"],r["form"],r["route"])!=("AUDIO","BINARY","REUSE"):continue
        turns=dialogs[s["release_id"]]
        q=turns[s["turn"]]["question"]
        history=[(v["question"],v["answer"]) for v in turns[:s["turn"]]]
        obs=model.assess(history,q)
        ranked=sorted([c for c in obs["candidates"] if len(c["facts"])==1],key=lambda c:-c["rank"])
        positions={"oracle":r["support"],"rank2":sorted(c["ref"] for c in ranked[:2])}
        cache={}
        for ids in positions.values():
            if tuple(ids) not in cache:
                cache[tuple(ids)]=predict(model,[history[i-1] for i in ids],q)
        output.append(dict(key=r["key"],stratum=s["stratum"],positions=positions,
                           by_source={k:cache[tuple(v)] for k,v in positions.items()}))
    path=HERE/"predictions.json"
    if path.exists():
        previous=read(path)["rows"]
        for first,second in zip(previous,output,strict=True):
            for row in (first,second):
                for result in row["by_source"].values():
                    for k in list(result):
                        if k.endswith("_ms"):del result[k]
            assert first==second
    else:
        sealfile(path,dict(prefix_review_sha=sha(HERE/"prefix_review.json"),rows=output))


if __name__=="__main__":
    main()

"""Native greedy generation from a frozen sequence or a saved set of inputs."""
import torch
from transformers import GenerationConfig
from open_design import LIMIT,INSTRUCTION


def interface(x,m):
    native=x.m.base if m=='qwen' else x.base
    tokenizer=(x.m.proc if m=='qwen' else x.proc).tokenizer
    end=native.generation_config.eos_token_id
    eos=list(end) if isinstance(end,(tuple,list)) else [int(end)]
    pad=tokenizer.pad_token_id
    return tokenizer,eos,eos[0] if pad is None else pad


def batch(x,m,inputs):
    # Each prompt is a separate causal context. The left padding is masked.
    sentences=[]
    for z,text in inputs:
        q=text+INSTRUCTION
        if z is None:
            values=x.template(q,False)
        else:
            left,right=x.template(q)
            values=torch.cat((left,z.to(x.dtype),right))
        sentences.append(values)
    n=max(map(len,sentences))
    values=sentences[0].new_zeros(len(sentences),n,sentences[0].size(-1))
    mask=torch.zeros((len(sentences),n),device=values.device,dtype=torch.long)
    for i,s in enumerate(sentences):
        values[i,-len(s):]=s
        mask[i,-len(s):]=1
    tok,eos,pad=interface(x,m)
    config=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=LIMIT,use_cache=True,
                            eos_token_id=eos,pad_token_id=pad)
    ids=x.m.lm.generate(inputs_embeds=values,attention_mask=mask,generation_config=config)
    assert ids.size(0)==len(inputs) and 1<=ids.size(1)<=LIMIT
    out=[]
    for answer in ids.tolist():
        end=next((j for j,k in enumerate(answer) if k in eos),None)
        assert end is not None or len(answer)==LIMIT
        text=answer if end is None else answer[:end+1]
        out.append(dict(ids=text,ended=end is not None,
                 text=tok.decode(text,skip_special_tokens=True,clean_up_tokenization_spaces=False)))
    return out


def ask_words(x,m,inputs,chunk=12):
    assert len(inputs)>0 and chunk>0
    records=[]
    for j in range(0,len(inputs),chunk):
        records.extend(batch(x,m,inputs[j:j+chunk]))
    assert len(records)==len(inputs)
    return records

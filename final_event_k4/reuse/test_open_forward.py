"""A miniature frozen Qwen checks left padding, full-vocabulary decoding and stopping."""
from types import SimpleNamespace
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from generate import ask_words


class Vocab:
    pad_token_id=0
    def decode(self,ids,**kwargs):
        return ' '.join(str(x) for x in ids if x not in (0,1,2))


class Synthetic:
    def __init__(self):
        config=Qwen2Config(hidden_size=64,intermediate_size=128,num_hidden_layers=3,num_attention_heads=4,
             num_key_value_heads=2,vocab_size=256,attn_implementation='sdpa',eos_token_id=[1,2],pad_token_id=0)
        lm=Qwen2ForCausalLM(config).eval().requires_grad_(False)
        self.m=SimpleNamespace(lm=lm,base=lm,proc=SimpleNamespace(tokenizer=Vocab()))
        self.base=self.m.lm
        self.proc=self.m.proc
        self.dtype=torch.float32
        self.left=torch.randn(4,64)*.02

    def template(self,text,with_audio=True):
        z=self.m.lm.get_input_embeddings()(torch.tensor([ord(c) for c in text]))
        return (self.left,z) if with_audio else z


@torch.no_grad()
def main():
    torch.manual_seed(47)
    x=Synthetic()
    a=torch.randn(50,64)*.02
    prompts=[(a,'How many?'),(a,'What is being played?'),(a,'Who?')]
    for model in ('qwen','dasheng'):
        together=ask_words(x,model,prompts)
        separate=ask_words(x,model,prompts,1)
        assert together==separate
        assert ask_words(x,model,[(None,'Who?')])[0]['ids']
    print('Masked batched and isolated short-answer generation agree.')


if __name__=='__main__':main()

"""Blind alternative lines for dialogue acts that depend on the conversation's introduction order."""
import json
from pathlib import Path
import torch
from transformers import AutoProcessor,Gemma3nForConditionalGeneration
D=Path('final_event_k4/context_transfer')
def main():
    root=D.parent/'cache/panel/gemma3n'
    proc=AutoProcessor.from_pretrained(root,local_files_only=True)
    model=Gemma3nForConditionalGeneration.from_pretrained(root,local_files_only=True,device_map={'':0},torch_dtype=torch.bfloat16).eval()
    acts={'recent':'Use only a singular pronoun to ask if the sound we have just discussed can be heard anywhere in the recording.',
          'return':'Ask if the sound we discussed immediately before I brought up SOUND_C can be heard anywhere in the recording. SOUND_C must occur as the conversational landmark. The earlier sound has no name available. Do not mention any other name, letter or placeholder.',
          'first':'Ask if the very first candidate sound that I asked about can be heard anywhere in the recording. Explicitly identify it by the order of my questions, with no names or letters.',
          'absent':'Ask if the SECOND candidate sound in the order of our questions is entirely absent from the entire recording. Explicitly identify it using its position in our conversation. Ask a negative yes/no question about absence. No sound names or placeholders.',
          'third':'Ask if the THIRD candidate sound in the order of our questions can be heard anywhere in the recording. Explicitly identify it by its position in the conversation. No names, letters or placeholders.'}
    acts['neg_rephrase']="Paraphrase this question: 'Was the sound I asked you about second completely absent from the recording?' REQUIREMENTS: each of your eight lines must use the word 'absent' or 'missing'; each must explicitly point to the second item I asked about. A Yes must mean that the item cannot be heard anywhere in the clip."
    p=D/'alternate_lines.json'; docs=json.loads(p.read_text()) if p.exists() else {}
    for i,(act,instruction) in enumerate(acts.items()):
        if act in docs:continue
        req='Write eight natural alternative phrasings of just ONE question for a listener. All eight numbered lines must ask the same thing. Each line must stand on its own as a complete question. Use the order of our conversation, not the time ordering of sounds. Write nothing beyond the eight questions. '+instruction
        prompt=proc.apply_chat_template([dict(role='user',content=[dict(type='text',text=req)])],tokenize=False,add_generation_prompt=True)
        ins=proc(text=prompt,return_tensors='pt',add_special_tokens=False).to('cuda')
        torch.manual_seed(118993+i)
        with torch.inference_mode():out=model.generate(**ins,do_sample=True,temperature=.85,top_p=.9,max_new_tokens=460,num_return_sequences=2,pad_token_id=proc.tokenizer.pad_token_id)
        docs[act]=dict(request=req,candidates=proc.tokenizer.batch_decode(out[:,ins['input_ids'].shape[1]:],skip_special_tokens=True))
        t=p.with_suffix('.part');t.write_text(json.dumps(docs,indent=2)+'\n');t.replace(p)
    print('Additional independent author pass complete')
if __name__=='__main__':main()

"""A blind writer generates dialogue frames without access to the audio, labels or models under test."""
import json
from pathlib import Path
import torch
from transformers import AutoProcessor, Gemma3nForConditionalGeneration

D=Path('final_event_k4/context_transfer')
TURNS=[
'Ask whether SOUND_A is audible in the clip. Include SOUND_A.',
'Introduce SOUND_B and ask whether it is audible. Include SOUND_B.',
'Ask again about the immediately preceding sound using a pronoun; ask if it is audible. No sound names.',
'Switch to SOUND_C; ask whether it can be heard. Include SOUND_C.',
'Return to the sound you asked about immediately before you introduced SOUND_C. Mention SOUND_C as a landmark in the conversation, explicitly ask if the earlier subject is audible anywhere.',
'Revisit the first sound you asked about, by order only. Ask whether it is audible.',
'Ask whether the second subject you introduced is entirely absent from the whole recording. No names. Ask only a yes/no question about absence.',
'Return to the third subject by order only. Ask if it is audible.']
def main():
    root=D.parent/'cache/panel/gemma3n'
    proc=AutoProcessor.from_pretrained(root,local_files_only=True)
    model=Gemma3nForConditionalGeneration.from_pretrained(root,local_files_only=True,device_map={'':0},torch_dtype=torch.bfloat16).eval()
    dest=D/'drafts.json'
    docs=json.loads(dest.read_text()) if dest.exists() else {}
    styles=['one colleague checking with another','a casual recording review','two listeners double-checking a clip','a field recordist asking a listener','a brief QA review','an informal listening conversation','a producer taking notes','an interview about possible sounds']
    for i,style in enumerate(styles):
        if str(i) in docs:continue
        req=f'Write eight short English yes/no questions in succession, in the voice of {style}. Use ordinary conversational language. The terms SOUND_A, SOUND_B, SOUND_C are literal placeholders for noun phrases like “a bell”; never invent their names. The questions refer to one entire recording. Order words describe our discussion, not sound timing. Use only numbered lines and no answers.\n'+'\n'.join(f'{j}. {t}' for j,t in enumerate(TURNS,1))
        chat=[dict(role='user',content=[dict(type='text',text=req)])]
        prompt=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        ins=proc(text=prompt,return_tensors='pt',add_special_tokens=False).to('cuda')
        torch.manual_seed(77156+i)
        with torch.inference_mode():
            out=model.generate(**ins,do_sample=True,temperature=.83,top_p=.9,max_new_tokens=300,num_return_sequences=3,pad_token_id=proc.tokenizer.pad_token_id)
        docs[str(i)]=dict(request=req,candidates=proc.tokenizer.batch_decode(out[:,ins['input_ids'].shape[1]:],skip_special_tokens=True))
        tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(docs,indent=2)+'\n');tmp.replace(dest)
    print('Completed',len(docs),'independently drafted frames')
if __name__=='__main__':main()

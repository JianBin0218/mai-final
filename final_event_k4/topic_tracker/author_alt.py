"""Generate independent, event-blind cross-references where the mixed-turn writer invents a new sound."""
import json
from pathlib import Path
import torch
from transformers import AutoProcessor,Gemma3nForConditionalGeneration
D=Path('final_event_k4/topic_tracker')
def main():
    names=json.loads((D/'briefs.json').read_text());folder=D.parent/'cache/panel/gemma3n'
    proc=AutoProcessor.from_pretrained(folder,local_files_only=True)
    model=Gemma3nForConditionalGeneration.from_pretrained(folder,local_files_only=True,device_map={'':0},torch_dtype=torch.bfloat16).eval()
    p=D/'alternates.json';out=json.loads(p.read_text()) if p.exists() else {}
    for g,terms in enumerate(names):
        k=str(g);n=len(terms)
        if k in out:continue
        kinds=['first','after1','third']+(['fourth'] if n==4 else [])
        rotates=g%len(kinds);kinds=kinds[rotates:]+kinds[:rotates]
        lines={'first':'the very first point I asked about','after1':('the topic I raised directly after my opening question','the subject I introduced between the opening subject and the third one','the subject I moved to as soon as we finished the initial question')[g%3], 'third':'the third topic on my original list','fourth':'the fourth topic on my original list'}
        req=f"""Two people are checking one audio clip. Their conversation has already introduced {n} distinct candidate noises. Neither you nor I know any of the sound names. Write {len(kinds)} different short yes/no follow-up questions, one numbered line each. Ask only if a particular noise is audible anywhere in the clip. Each question must explicitly describe its antecedent by the order of the QUESTIONS in the conversation. A reader should be able to tell which numbered topic is intended. Do not describe an acoustic property, guess a sound, or refer to when the sound occurs on the recording. Use natural conversational wording. The four words 'topic', 'point', 'thing' and 'question' can be varied freely. Write no answers."""
        for j,key in enumerate(kinds,1):req+=f"\nLine {j} asks about {lines[key]}."
        chat=[dict(role='user',content=[dict(type='text',text=req)])]
        prompt=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        ins=proc(text=prompt,return_tensors='pt',add_special_tokens=False).to('cuda')
        torch.manual_seed(104605+g)
        with torch.inference_mode():ids=model.generate(**ins,do_sample=True,top_p=.92,temperature=.85,max_new_tokens=160,num_return_sequences=2,pad_token_id=proc.tokenizer.pad_token_id)
        out[k]=dict(kinds=kinds,prompt=req,text=proc.tokenizer.batch_decode(ids[:,ins['input_ids'].shape[1]:],skip_special_tokens=True))
        tmp=p.with_suffix('.part');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(p)
    print('Alternate language drafts complete',len(out))
if __name__=='__main__':main()

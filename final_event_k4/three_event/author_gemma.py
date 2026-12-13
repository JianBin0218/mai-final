"""A second blind writer after the small Llama produced ambiguous references in the language-only pilot."""
import json
from pathlib import Path
import torch
from transformers import AutoProcessor,Gemma3nForConditionalGeneration

D=Path('final_event_k4/three_event')
def main():
    names=json.loads((D/'author_inputs.json').read_text())
    folder=D.parent/'cache/panel/gemma3n'
    proc=AutoProcessor.from_pretrained(folder,local_files_only=True)
    model=Gemma3nForConditionalGeneration.from_pretrained(folder,local_files_only=True,device_map={'':0},torch_dtype=torch.bfloat16).eval()
    p=D/'author_gemma.json'
    out=json.loads(p.read_text()) if p.exists() else {}
    for i,abc in enumerate(names):
        if str(i) in out:continue
        visits=[(2,0,1,2),(1,2,0,1),(0,2,1,0),(2,1,0,2)][i%4]
        plan=[(0,0),(1,0),(2,0)]+[(r,int(j==(i//4)%4)) for j,r in enumerate(visits)]
        speaker=['a field recordist and a colleague','a film editor checking a found recording','a researcher annotating one clip','two friends replaying a phone recording','a producer checking a sound library entry'][i%5]
        core=f"""Write seven short questions in natural spoken English between {speaker}. Output only the seven numbered lines spoken by the questioner. The other person can respond yes OR no to every turn. They are checking a single recording for three sounds: {', '.join(abc)}. They don't know which are present. Make it sound like one conversation.
Introduce a new subject in each of the first three questions. Name {abc[0]} in question 1, {abc[1]} in question 2, {abc[2]} in question 3. Ask only if it occurs anywhere on the recording.
In the last four questions the speaker doubles back to earlier subjects. Make each subject unambiguous to a person following the conversation but do not repeat the sound's name. A vague 'it' alone when changing the subject is ambiguous. Refer to the order of the three topics in the conversation, or to an unmistakable description of that particular topic, and vary your phrasing.
"""
        for k,(r,inv) in enumerate(plan[3:],4):
            core+=f"Question {k} returns to topic {r+1} ({abc[r]}). Ask if it was {'entirely absent from' if inv else 'audible anywhere in'} the clip.\n"
        core+="Only ask presence or absence. Do not ask about timing, acoustics, volume or causes. Keep it concise enough for a real conversation."
        chat=[dict(role='user',content=[dict(type='text',text=core)])]
        prompt=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        ins=proc(text=prompt,return_tensors='pt',add_special_tokens=False).to('cuda')
        torch.manual_seed(71502+i)
        with torch.inference_mode():
            ids=model.generate(**ins,do_sample=True,top_p=.93,temperature=.78,max_new_tokens=325,num_return_sequences=3,pad_token_id=proc.tokenizer.pad_token_id)
        out[str(i)]=dict(request=core,labels=abc,plan=plan,candidates=proc.tokenizer.batch_decode(ids[:,ins['input_ids'].shape[1]:],skip_special_tokens=True))
        temp=p.with_suffix('.part');temp.write_text(json.dumps(out,indent=2)+'\n');temp.replace(p)
    print('Independent author complete:',len(out))
if __name__=='__main__':main()

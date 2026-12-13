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
    p=D/'author_references.json'
    out=json.loads(p.read_text()) if p.exists() else {}
    for i,abc in enumerate(names):
        if str(i) in out:continue
        visits=[(2,0,1,2),(1,2,0,1),(0,2,1,0),(2,1,0,2)][i%4]
        plan=[(0,0),(1,0),(2,0)]+[(r,int(j==(i//4)%4)) for j,r in enumerate(visits)]
        speaker=['a field recordist and a colleague','a film editor checking a found recording','a researcher annotating one clip','two friends replaying a phone recording','a producer checking a sound library entry'][i%5]
        # Keep object names out of the reference writer's prompt altogether.
        # This permits elliptical turns without accidentally leaking the answer via a sound name.
        core=f"""A speaker is in a conversation with {speaker}. They have already asked three yes/no questions about different possible sounds in ONE recording. Call the subjects of these three questions the first, middle and last topic. No one has told you the names of the sounds or whether any were present.
Write the speaker's next FOUR lines, numbered 1 through 4. Each is ONE natural yes/no question. They are returning to earlier topics, so identify which subject they mean unambiguously by its place in the conversation. A listener seeing the full dialogue must know which of the three they mean. The places in the conversation are about what the speaker asked, not the timeline of the audio. Don't give these unknown sounds names or properties. Keep the questions conversational and vary your wording."""
        for k,(r,inv) in enumerate(plan[3:],1):
            core+=f"\nLine {k}: Go back to the {('opening','middle','last of the three introductory')[r]} topic and ask whether it was {'entirely missing' if inv else 'audible anywhere'} in this take."
        core+="\nOutput only the four numbered questions."
        chat=[dict(role='user',content=[dict(type='text',text=core)])]
        prompt=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        ins=proc(text=prompt,return_tensors='pt',add_special_tokens=False).to('cuda')
        torch.manual_seed(71502+i)
        with torch.inference_mode():
            ids=model.generate(**ins,do_sample=True,top_p=.93,temperature=.78,max_new_tokens=180,num_return_sequences=3,pad_token_id=proc.tokenizer.pad_token_id)
        out[str(i)]=dict(request=core,labels=abc,plan=plan,candidates=proc.tokenizer.batch_decode(ids[:,ins['input_ids'].shape[1]:],skip_special_tokens=True))
        temp=p.with_suffix('.part');temp.write_text(json.dumps(out,indent=2)+'\n');temp.replace(p)
    print('Independent author complete:',len(out))
if __name__=='__main__':main()

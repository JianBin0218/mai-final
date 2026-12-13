"""Independent local text model. Its only study-specific inputs are three event names and a conversation brief."""
import json,sys,re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
D=Path('final_event_k4/three_event')
R=D.parent
def swap_save(p,v):
    t=p.with_suffix('.part')
    t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)

def plan(i):
    visits=[(2,0,1,2),(1,2,0,1),(0,2,1,0),(2,1,0,2)][i%4]
    return [(0,0),(1,0),(2,0)]+[(role,int(j==(i//4)%4)) for j,role in enumerate(visits)]
def main():
    labels=json.loads((D/'author_inputs.json').read_text())
    path=R/'cache/panel/llama'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,local_files_only=True).eval().to('cuda')
    dest=D/'author_raw.json'
    result=json.loads(dest.read_text()) if dest.exists() else {}
    for i,names in enumerate(labels):
        if str(i) in result:continue
        a,b,c=names
        system="You write realistic everyday English dialogue for an audio annotation exercise. Output only numbered questions. A listener can answer each with yes or no. Never invent an answer."
        prompts=plan(i)
        steps="\n".join(f"{t+1}. Return to the {('first','second','third')[role]} subject you asked about. Without naming the event, ask whether it was {'absent throughout' if neg else 'audible at some point'}. Use the conversation to identify your subject clearly." for t,(role,neg) in enumerate(prompts) if t>=3)
        content=f"""Two colleagues are checking what is audible in one recording. Write ONLY the questioner's side: seven short, conversational questions, one per numbered line. Use this order of topics.
1. Ask if you can hear {a}.
2. Turn to {b}; ask if it is audible.
3. Introduce {c}; ask whether you can hear it.
{steps}
These are questions about whether something occurs anywhere in this one clip. Distinguish the order of OUR QUESTIONS from the time of sounds on the recording. Avoid questions about loudness, location, sequence, quality, or anyone's ability to remember. Vary the wording. No headings, stage directions or assistant responses."""
        messages=[dict(role='system',content=system),dict(role='user',content=content)]
        inputs=tok.apply_chat_template(messages,add_generation_prompt=True,return_tensors='pt').to('cuda')
        torch.manual_seed(43182+i)
        with torch.inference_mode():
            outputs=model.generate(inputs,attention_mask=torch.ones_like(inputs),do_sample=True,num_return_sequences=4,max_new_tokens=310,temperature=.75,top_p=.92,pad_token_id=tok.eos_token_id)
        result[str(i)]=dict(labels=names,plan=prompts,requests=messages,candidates=tok.batch_decode(outputs[:,inputs.shape[1]:],skip_special_tokens=True))
        swap_save(dest,result)
    print('Generated blinded independent scripts:',len(result))
if __name__=='__main__':main()

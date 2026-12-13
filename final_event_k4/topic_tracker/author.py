"""A blind, local writer drafts an interleaved conversation and two alternative phrasings per part."""
import json,os,sys
from pathlib import Path
import torch
from transformers import AutoProcessor,Gemma3nForConditionalGeneration
D=Path('final_event_k4/topic_tracker')
def main():
    briefs=json.loads((D/'briefs.json').read_text())
    folder=D.parent/'cache/panel/gemma3n'
    device=os.environ.get('TOPIC_AUTHOR_DEVICE','cuda')
    if device=='cpu':torch.set_num_threads(4)
    proc=AutoProcessor.from_pretrained(folder,local_files_only=True)
    model=Gemma3nForConditionalGeneration.from_pretrained(folder,local_files_only=True,device_map={'':device},torch_dtype=torch.bfloat16).eval()
    p=D/'author_raw.json';out=json.loads(p.read_text()) if p.exists() else {}
    for g,terms in enumerate(briefs):
        k=str(g);n=len(terms)
        if k in out:continue
        # A return to B before all topics are introduced is a recency control.
        # The later two B returns require navigation of a changed conversation state.
        plan=['intro0','intro1','recent1','intro2']+(['intro3'] if n==4 else [])+['latest','anchor1','first','third','after1']+(['fourth'] if n==4 else [])
        # Vary the position of the opening-topic revisit so a turn-number strategy fails.
        if g%2: plan.remove('first');plan.insert(plan.index('anchor1'),'first')
        if g%3==0:plan.remove('third');plan.append('third')
        intro='Write '+str(n)+' concise conversational yes/no questions for a person listening to one recording. Each line introduces its own candidate sound and asks whether it is audible anywhere. Use the given sound expression explicitly on its line. Do not speculate about more particular sources, actions or times. Use one numbered line per question. Candidate sounds in order: '+', '.join(terms)+'.'
        anchor=f"Write ONE conversational yes/no question. In a discussion of a recording I had asked about several possible sounds one after another. I now want the sound I introduced immediately BEFORE I brought up {terms[2]}. Ask if that earlier sound was {'completely absent' if g%2 else 'audible'} anywhere in the clip. Mention {terms[2]} explicitly as the landmark in the conversation. Do not pretend to know the name of the earlier sound. Make it clear I mean before my QUESTION, not earlier on the recording. Output only the question."
        names=['opening subject','next subject','third subject','fourth subject']
        instructions={'recent1':"Continue asking about the topic of the immediately preceding question using only a pronoun or ellipsis. Ask if it was audible.",
         'latest':"Continue asking about the last introduction with a pronoun. Ask whether that same sound was entirely absent.",
         'first':"Go back to the opening topic and ask if it was audible.",
         'third':"Revisit specifically the third of the original introductions. Ask if it was audible.",
         'after1':"Return to the subject you originally moved on to right after the opening topic. Ask if it was audible. Avoid the word middle.",
         'fourth':"Ask again about the fourth introduction, about whether it was audible."}
        lines=[]
        for j,kind in enumerate(plan,1):
            brief=('An introduction: '+names[int(kind[-1])]+'.' if kind.startswith('intro') else
                   'An already written question about the topic originally introduced before the third one.' if kind=='anchor1' else instructions[kind])
            lines.append(f'Turn {j}. {brief}')
        ref="You write the listener's side of a natural English conversation about one recording. The names of the sounds are withheld. The order below is the order of the CONVERSATION, not the temporal order of the audio. For each turn marked as an introduction or already written, output the line number and a dash. For every other turn write one brief yes/no question. Make the intended subject clear from the dialogue, without inventing sound names. Only ask about presence or absence. Vary the wording, avoid stage directions. Number each output with the ORIGINAL turn number.\n"+'\n'.join(lines)
        partial=D.parent/'tmp'/f'topic-author-{g}.json'
        doc=json.loads(partial.read_text()) if partial.exists() else dict(terms=terms,plan=plan)
        for idx,(field,req,limit) in enumerate([('intro',intro,155),('anchor',anchor,90),('ref',ref,260)]):
            if field in doc:continue
            chat=[dict(role='user',content=[dict(type='text',text=req)])]
            prompt=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
            ins=proc(text=prompt,return_tensors='pt',add_special_tokens=False).to(device)
            torch.manual_seed(71930+g*7+idx)
            with torch.inference_mode():
                ids=model.generate(**ins,do_sample=True,top_p=.92,temperature=.8,max_new_tokens=limit,num_return_sequences=2,pad_token_id=proc.tokenizer.pad_token_id)
            doc[field]=dict(prompt=req,text=proc.tokenizer.batch_decode(ids[:,ins['input_ids'].shape[1]:],skip_special_tokens=True))
            tmp=partial.with_suffix('.part');tmp.write_text(json.dumps(doc));tmp.replace(partial)
        out[k]=doc
        temp=p.with_suffix('.part');temp.write_text(json.dumps(out,indent=2)+'\n');temp.replace(p)
    print('Blind author finished',len(out))
if __name__=='__main__':main()

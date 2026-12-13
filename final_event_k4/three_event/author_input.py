import json
from pathlib import Path
D=Path('final_event_k4/three_event')
NAMES={'Glass':'glass making a sound', 'Tap':'a tapping sound','Cutlery_and_silverware':'cutlery making noise','Walk_and_footsteps':'footsteps','Whoosh_and_swoosh_and_swish':'a whooshing sound','Thump_and_thud':'a thud','Female_speech_and_woman_speaking':'a woman speaking','Male_speech_and_man_speaking':'a man speaking','Coin_(dropping)':'a coin dropping','Dishes_and_pots_and_pans':'dishes or pans making noise','Sliding_door':'a sliding door','Toilet_flush':'a toilet flushing','Chink_and_clink':'a clinking sound','Wood':'wood making a sound','Pour':'something being poured','Tick':'a ticking sound','Shatter':'something shattering'}
labels=[r['labels'] for r in json.loads((D/'pool.json').read_text())[::8]]
(D/'author_inputs.json').write_text(json.dumps([[NAMES.get(k,k.lower()) for k in row] for row in labels],indent=2)+'\n')

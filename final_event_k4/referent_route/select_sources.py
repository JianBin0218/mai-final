from pathlib import Path
import sys, json, importlib.util
from concurrent.futures import ThreadPoolExecutor
root=Path("final_event_k4")
out=root/"referent_route"
sys.path.insert(0,str((root/"adaptive_route").resolve()))
spec=importlib.util.spec_from_file_location("balanced_sources",root/"adaptive_route/prepare.py")
s=importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
for name in "Knock Slam Chatter Conversation Singing Sneeze Applause Bus Motorcycle Skateboard Doorbell Telephone Train Microwave_oven Hiss Crackle Whispering Frog Screaming Splash_and_splatter Frying_(food) Cheering Clock Crowd Zipper_(clothing) Knock Gong Sigh Sawing Shatter Crumpling_and_crinkling Piano Printer Ringtone Zipper_(clothing) Accordion Tambourine Trumpet Harmonica".split():
    s.WORDS[name]=(name.replace("_"," "),)*2
prior=[]
for folder in ("adaptive_route","natural_dialog"):
    prior+=json.loads((root/folder/"manifest.json").read_text())
rows=[]
for split in ("dev","eval"):
    d=root/("cache/opus_confirm" if split=="dev" else "cache/confirm")
    if split=="dev":tree=s.metadata()
    else:tree={Path(v["path"]).stem:(v["size"],v["lfs"]["oid"]) for v in json.loads((d/"eval_files.json").read_text())}
    catalog=(tree,json.loads((d/(split+"_clips_info_FSD50K.json")).read_text()),d/(split+".csv"))
    block,_=s.select(additional=prior+rows,random_seed=77261+len(rows),max_groups=20-len(rows)//4,max_class=2,catalog=catalog,start_counts=rows[::4])
    for c in block:
        c.update(group=c["group"]+len(rows)//4,subset=split,path=str(d/"audio"/(c["id"]+".wav")))
    rows+=block
    if len(rows)==80: break
assert len(rows)>=32
p=out/"pool.json"
data=json.dumps(rows,indent=2)+"\n"
if p.exists(): assert p.read_text()==data
else:p.write_text(data)
print([(v["group"],v["wlabel"],v["tlabel"]) for v in rows[::4]],flush=True)
from prepare import get_audio
with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(lambda c:s.download(c) if c["subset"]=="dev" else get_audio(c),rows))

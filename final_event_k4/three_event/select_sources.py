"""Select natural three-event octets; neither audio models nor their predictions enter selection."""
import csv,itertools,json,random,sys
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R=Path("final_event_k4")
D=R/"three_event"
read=lambda p:json.loads(p.read_text())
# Leaf-level/identifiable concepts, with redundant sound-family pairs excluded below.
LEX="""Applause Bark Bell Bicycle_bell Bird Boiling Breathing Bus Camera Chatter Cheering Church_bell Clock Clapping Conversation Cough Crackle Cricket Crowd Crying_and_sobbing Dishes_and_pots_and_pans Door Doorbell Drill Drum Engine Fireworks Frog Guitar Hammer Hiss Knock Laughter Meow Motorcycle Ocean Piano Printer Rain Ringtone Run Sawing Screaming Shatter Sigh Singing Siren Skateboard Slam Sneeze Squeak Telephone Thunder Traffic_noise_and_roadway_noise Train Trumpet Typing Vehicle_horn_and_car_horn_and_honking Walk_and_footsteps Water_tap_and_faucet Waves_and_surf Whispering Wind Writing Zipper_(clothing) Splash_and_splatter Keys_jangling Microwave_oven Chewing_and_mastication Cowbell Coin_(dropping) Finger_snapping Fart Frying_(food) Gong Harmonica Percussion Snare_drum Tap Tearing Water_drops Chime Cutlery_and_silverware Drawer_open_or_close Clapping Gasp Giggle Gurgling Mechanical_fan Pour Scream Scratching_(performance_technique) Shout Strum Tambourine Tick-tock Ticking Whoosh_and_swoosh_and_swish""".split()
families=[s.split() for s in ("Bell Bicycle_bell Church_bell Cowbell Chime Doorbell","Drum Percussion Snare_drum Tambourine","Chatter Crowd Conversation Cheering Applause Clapping","Motorcycle Engine Bus Train Traffic_noise_and_roadway_noise","Waves_and_surf Ocean","Clock Tick-tock","Sigh Breathing Gasp","Door Slam Drawer_open_or_close","Guitar Strum","Shout Screaming Cheering","Bird Chirp_and_tweet","Singing Choir","Telephone Ringtone","Run Walk_and_footsteps","Water_drops Rain","Laughter Giggle","Dishes_and_pots_and_pans Cutlery_and_silverware")]
LEX += """Speech Music Water Car Dog Cat Siren Bicycle Aircraft Boat_and_Water_vehicle Fixed-wing_aircraft_and_airplane Buzz Boom Fire Accordion Bass_guitar Acoustic_guitar Electric_guitar Drip Chick Chicken_and_rooster Crow Gull_and_seagull Insect Male_speech_and_man_speaking Female_speech_and_woman_speaking Child_speech_and_kid_speaking Cymbal Chink_and_clink Crack Hammer Purr Glass Growling Idling Rattle Tick Fire Alarm Toilet_flush Scissors Wind_chime Crumpling_and_crinkling Stream Truck Gasp Sliding_door Thump_and_thud Wood Explosion""".split()
families += [f.split() for f in ("Speech Chatter Conversation Whispering Male_speech_and_man_speaking Female_speech_and_woman_speaking Child_speech_and_kid_speaking Shout", "Music Singing Guitar Electric_guitar Acoustic_guitar Bass_guitar Piano Trumpet Harmonica Drum Cymbal Snare_drum Tambourine Percussion Accordion Strum", "Water Rain Water_tap_and_faucet Pour Waves_and_surf Ocean Stream Drip Splash_and_splatter Gurgling Boiling", "Motorcycle Engine Bus Car Traffic_noise_and_roadway_noise Train Truck Idling", "Dog Bark Growling", "Cat Meow Purr", "Door Slam Sliding_door", "Clock Tick Tick-tock", "Bell Bicycle_bell Cowbell Chime Wind_chime Church_bell Doorbell", "Bird Crow Chicken_and_rooster Gull_and_seagull", "Cricket Insect", "Fireworks Explosion Boom", "Siren Alarm", "Aircraft Fixed-wing_aircraft_and_airplane", "Wood Door", "Bird Animal")]
def sources():
    used=[]
    for folder in ("confirm","read_length","split_store","opus_confirm","route_replication","adaptive_route","natural_dialog","referent_route"):
        obj=read(R/folder/"manifest.json")
        used+=obj if isinstance(obj,list) else obj["dev"]+obj["test"]
    users={v['uploader'] for v in used};ids={v['id'] for v in used};hashes={v['sha256'] for v in used}
    ids.update(read(R/'query_transfer/urban/excluded_parents.json'))
    ids.update(r['fsID'] for r in csv.DictReader((R/'query_transfer/urban/metadata.csv').open()))
    ids.update(p.name.split('-')[1] for p in (R/'sources').glob('*-*-*-*.wav'))
    rows={}
    for split in ['dev','eval']:
        cache=R/('cache/opus_confirm' if split=='dev' else 'cache/confirm')
        tree=read(cache/'tree.json') if split=='dev' else {Path(v['path']).stem:(v['size'],v['lfs']['oid']) for v in read(cache/'eval_files.json')}
        info=read(cache/(split+'_clips_info_FSD50K.json'))
        for r in csv.DictReader((cache/(split+'.csv')).open()):
            i=r['fname'];u=info[i]['uploader'];size,h=tree[i];sec=(size-44)/88200
            if not u or u in users or i in ids or h in hashes or not 2.5<=sec<=18: continue
            rows[i]=(set(r['labels'].split(',')),u,h,split,sec)
    return rows

def select():
    ds=sources()
    anchors=defaultdict(list)
    for i,(ls,*_) in ds.items():
        for labels in itertools.combinations(sorted(ls.intersection(LEX)),3):
            if not any(len(set(f).intersection(labels))>=2 for f in families):
                anchors[labels].append(i)
    rng=random.Random(577181); out=[]; used=set(); hashes=set();counts=Counter()
    triples=list(anchors);rng.shuffle(triples)
    for g in range(20):
        choices=sorted(triples,key=lambda x:(max(counts[l] for l in x),sum(counts[l] for l in x)))
        for triple in choices:
            a,b,c=triple
            pools=defaultdict(list)
            for i,(ls,u,h,_,sec) in ds.items():
                if u not in used and h not in hashes:
                    pools[tuple(int(l in ls) for l in triple)].append(i)
            if len(pools)!=8:continue
            for bits in pools: rng.shuffle(pools[bits])
            users=used.copy();hs=hashes.copy();batch=[]
            for bits,options in sorted(pools.items(), key=lambda kv:len(kv[1])):
                i=next((k for k in options if ds[k][1] not in users and ds[k][2] not in hs),None)
                if i is None:break
                users.add(ds[i][1]);hs.add(ds[i][2]);batch.append((i,bits))
            if len(batch)==8:break
        else:break
        used,hashes=users,hs
        triples.remove(triple);counts.update(triple)
        order=list(range(3));rng.shuffle(order)
        for i,bits in batch:
            ls,u,h,sp,_=ds[i]
            p=R/('cache/opus_confirm' if sp=='dev' else 'cache/confirm')/'audio'/(i+'.wav')
            out.append(dict(id=i,uploader=u,sha256=h,path=str(p),subset=sp,group=g,labels=[triple[k] for k in order],bits=[bits[k] for k in order]))
    return out

def main():
    p=D/'pool.json'
    if not p.exists() or "--select" in sys.argv:
        rows=select();p.write_text(json.dumps(rows,indent=2)+'\n')
    rows=read(p)
    print(len(rows), [r['labels'] for r in rows[::8]],flush=True)
    if '--download' in sys.argv:
        sys.path.insert(0,str((R/'opus_confirm').resolve()))
        from prepare_study import download
        from prepare import get_audio
        with ThreadPoolExecutor(3) as ex: list(ex.map(lambda c:(download if c['subset']=='dev' else get_audio)(c),rows))
if __name__=='__main__': main()

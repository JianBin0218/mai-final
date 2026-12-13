"""Audit project-held-out source identities, exact waveform payloads, and repeated rooms or participants."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import wave

from intake import CACHE, OUT
from spoken_repairs.intake_meetings import transcripts
from trace_cost import digest,read


def avsd():
    base=read(OUT/"sample.json")["samples"]
    polar=read(OUT/"polar_readout/sample.json")["samples"]
    repairs=read(OUT/"human_repairs/candidates.json")["rows"]
    crossed=[r for p in read(OUT/"natural_crossover/candidates.json")["pairs"] for r in p["cases"]]
    accepted=[r for p in read(OUT/"natural_crossover/panel.json")["pairs"] for r in p["cases"]]
    byte=read(OUT/"acoustic_memory/sample.json")["cases"]
    extra=read(OUT/"answer_support/sample.json")["cases"]
    mapping=read(CACHE/"dict_charades_mapping.json")
    groups=dict(development=[r for r in base if r["split"]=="dev"],primary=[r for r in base if r["split"]=="test"],
                polarity=polar,repair_screen=repairs,crossover_screen=crossed,archive=byte,confirmation=extra)
    ids={name:{r["video"] for r in rows} for name,rows in groups.items()}
    for rows in groups.values():
        for r in rows:
            assert mapping[r["video"]]==(r.get("release_id") or r["release"])
            assert r["key"]==f'{r["video"]}-{r["turn"]}'
    assert all(r["heldout"]==(r["video"] not in (ids["development"]|ids["primary"]|ids["polarity"])) for r in repairs)
    decisions=read(OUT/"human_repairs/decisions.json")["rows"]
    repair_eval={r["key"] for r in decisions}
    evaluated_turns={(r["key"].split("-")[0],r["original_or_revised_turn"]) for r in decisions}
    assert len(evaluated_turns)==len(decisions)
    assert repair_eval<={r["key"] for r in repairs if r["heldout"]}
    intersections={f'{a}/{b}':sorted(ids[a]&ids[b]) for a,b in combinations(groups,2) if ids[a]&ids[b]}
    assert all("repair_screen" in group for group in intersections)
    assert len(set.union(*(v for k,v in ids.items() if k!="confirmation")))==read(OUT/"answer_support/sample.json")["used"]
    sets={"media_all.json":ids["development"]|ids["primary"],"answer_support/media.json":ids["confirmation"],
          "natural_crossover/media.json":{r["video"] for r in accepted},"acoustic_memory/media.json":ids["archive"]}
    hashes={};media={}
    for name,expected in sets.items():
        rows=read(OUT/name)["clips"]
        assert {r["video"] for r in rows}==expected and len(rows)==len(expected)
        zero=[]
        for r in rows:
            assert r["status"]=="decoded"
            p=Path(r["path"]);assert digest(p)==r["wav_sha256"]
            with wave.open(str(p)) as f:
                assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(1,2,16000,r["samples"])
                pcm=f.readframes(f.getnframes())
            sig=sha256(pcm).hexdigest()
            assert sig not in hashes,(hashes.get(sig),r["video"])
            hashes[sig]=r["video"]
            assert (pcm.count(0)==len(pcm))==r["silent"]
            if r["silent"]:zero.append(r["video"])
        media[name]=dict(n=len(rows),exact_zero=sorted(zero),manifest=digest(OUT/name))
    return dict(source_video_counts={k:len(v) for k,v in ids.items()},screen_overlaps=intersections,
                evaluated_repair_turns=len(evaluated_turns),evaluated_repair_source_keys=len(repair_eval),evaluated_repair_videos=len({k.split("-")[0] for k in repair_eval}),
                unique_decoded_pcm=len(hashes),media=media)


def icsi():
    d=OUT/"spoken_reference";sr=OUT/"spoken_repairs"
    screen=read(sr/"candidates.json")["rows"];early=read(d/"sources.json")["cases"]
    later=read(d/"transfer_sample.json");accepted=read(d/"transfer_results.json")["rows"]
    development=read(d/"quote_cases.json");pcm=read(d/"pcm_media.json")["cases"]
    used={r["meeting"] for r in screen+early};new={r["meeting"] for r in later["rows"]}
    assert used==set(later["excluded"]) and not used & new and len(used|new)==75
    assert set(accepted)=={r["key"] for r in pcm}
    data=transcripts()
    def speakers(keys):
        found={}
        for k in keys:
            m,i=k.split("-")
            q=next(r for r in data[m] if r["id"]==int(i))
            assert q["speaker"]
            found[k]=q["speaker"]
        return found
    old=speakers(development);fresh=speakers(accepted);previous=set(old.values())
    assert all(speakers([c["key"]])[c["key"]]==c["query"]["speaker"] for c in later["rows"])
    summary={}
    for group in ("all","reference","repetition"):
        selected={k:v for k,v in fresh.items() if group=="all" or accepted[k]["kind"]==group}
        seen={k for k in selected if selected[k] in previous}
        summary[group]=dict(requests=len(selected),requesters=len(set(selected.values())),seen_requests=len(seen),
                            seen_requesters=len(set(selected.values())&previous),unseen_requests=len(selected)-len(seen))
    for case in pcm:
        for a in case["wave"].values():assert digest(Path(a["path"]))==a["sha256"]
    return dict(candidate_meetings=len(new),excluded_prior_screen_meetings=len(used),
                transfer_meetings=len({r["meeting"] for r in pcm}),prior_route_development_turns=len(old),
                prior_route_development_requesters=len(previous),requester_overlap=summary,
                verified_pcm_clips=sum(len(r["wave"]) for r in pcm))


def starss():
    d=OUT/"order_control"
    earlier=read(OUT.parent/"context_transfer/sources.json")["parents"]
    clips=read(d/"clips.json")["pairs"];accepted={r["parent"] for r in read(d/"language.json")["cases"] if r["questions"]}
    assert accepted<={r["parent"] for r in clips}
    assert not {r["parent"] for r in earlier}&{r["parent"] for r in clips}
    assert not {r["sha256"] for r in earlier}&{r["source_sha256"] for r in clips}
    prior_rooms={int(r["parent"].split("_room")[1].split("_")[0]) for r in earlier}
    rooms=Counter(r["room"] for r in clips if r["parent"] in accepted)
    for r in clips:
        for c in r["clips"]:assert digest(Path(c["path"]))==c["wav_sha256"]
    return dict(prior_parents=len(earlier),new_candidate_parents=len(clips),accepted_parents=len(accepted),
                accepted_per_room=dict(sorted((str(k),v) for k,v in rooms.items())),
                prior_rooms=len(prior_rooms),shared_accepted_rooms=sorted(prior_rooms&rooms.keys()),
                prior_and_candidate_parent_hash_overlap=0)


if __name__=="__main__":
    manifests=["sample.json","polar_readout/sample.json","human_repairs/candidates.json","human_repairs/decisions.json",
               "natural_crossover/candidates.json","natural_crossover/panel.json","acoustic_memory/sample.json",
               "answer_support/sample.json","spoken_repairs/candidates.json","spoken_reference/sources.json",
               "spoken_reference/transfer_sample.json","spoken_reference/transfer_results.json","spoken_reference/quote_cases.json",
               "spoken_reference/pcm_media.json","order_control/clips.json","order_control/language.json"]
    files=[OUT/name for name in manifests]+[CACHE/"CAP.json",CACHE/"dict_charades_mapping.json",
               CACHE.parent/"icsi/original.zip",OUT.parent/"context_transfer/sources.json",Path(__file__)]
    result=dict(avsd=avsd(),icsi=icsi(),starss=starss(),inputs={str(p):digest(p) for p in files},
                language_source={"avsd":"Published human-authored audiovisual dialogue turns; original matched histories and explicitly crossed controls.",
                                 "icsi":"Transcripts of spontaneous human meeting speech with observed next turns.",
                                 "starss":"Controlled model-authored dialogue on human-recorded sound scenes."})
    path=OUT/"source_overlap.json"
    if not path.exists() or read(path)!=result:
        stage=path.with_suffix(".pending")
        stage.write_text(json.dumps(result,indent=2)+"\n")
        stage.replace(path)
    print("Verified AVSD payloads, ICSI meetings and requesters, and STARSS parent recordings and rooms.")

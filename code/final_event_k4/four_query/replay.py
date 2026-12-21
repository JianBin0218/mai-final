"""Recompute the four-vector study from logged option scores. Requires NumPy, no model or sound."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from cohorts import HERE, SPLITS, get_scores, read, sha
from selection import MODELS, ARMS, SEEDS, EPOCHS, PILOTS
from integrity import OUT, T, WIDTH, direct_count, verify_sources, validate_trials, check_logits
from rates import analyze, metrics, macro, pair_changes, orientation_loss, B, GROUP_SEED, FIT_SEED


def summary_rows(v):
    return {k:float(100*v.mean()) for k,v in metrics(v).items()}


def development(m):
    raw,meta = get_scores(OUT/(m+"-development.npz"))
    selection = meta["selection"]
    expected = []
    for name in PILOTS:
        for ep in EPOCHS:
            p = f"{name}_blind_ep{ep:02}"
            scores = raw[p].reshape(32,1,4,4,2,2)
            value = direct_count(scores)[1].mean()
            row = meta["pilots"][name+"_blind"]["records"][ep]
            assert abs(value*100-row["development"]["redirect_pair"])<=.005001
            expected.append(dict(name=name,epoch=ep,rate=value,predictions=row["pred"]))
    assert expected==selection["candidates"]
    best = max(expected,key=lambda x:(x["rate"],-x["epoch"],-PILOTS.index(x["name"])))
    assert best["name"]==selection["training"] and best["epoch"]==selection["epoch"]
    tables = {}
    for name in ("frame",*PILOTS):
        rounds = {}
        for arm in ("current","blind"):
            trace = meta["pilots"][name+"_"+arm]
            assert trace["settings"]["seed"]==17
            for row in trace["records"]:
                if "development" not in row:
                    continue
                ep = row["epoch"]
                score = raw[f"{name}_{arm}_ep{ep:02}"].reshape(32,1,4,4,2,2)
                report = summary_rows(score)
                assert abs(report["P"]-row["development"]["redirect_pair"])<=.005001
                rounds.setdefault(str(ep),{})[arm] = report
        cues = raw[name+"_intervention"].reshape(32,1,4,4,5,2,2)
        cue = check_logits(dict(intervention=cues))
        diagnostic = {k:float(row["P"].mean()*100) for k,row in cue.items()}
        selected = meta["pilots"][name+"_intervention"]
        assert selected["epoch"]==max((int(e) for e in rounds if int(e)),key=lambda e:round(rounds[str(e)]["current"]["P"],2))
        tables[name] = dict(rounds=rounds,diagnostics=diagnostic,diagnostic_epoch=selected["epoch"])
    settings = []
    for entry in meta["training"]:
        seed,arm = entry["seed"],entry["arm"]
        trace = entry["fit"]
        cfg = trace["settings"]
        ep = selection["epoch"]
        assert cfg["seed"]==seed and cfg["name"]==entry["name"] and cfg["model"]==m
        assert cfg["batch"]==24 and cfg["lr"]==.0004 and cfg["bias_lr"]==.004
        assert cfg["epochs"]==6 and cfg.get("stop_epoch",ep)==ep==entry["epoch"]
        assert cfg["extra"]==(arm!="repeat")
        varied = best["name"]=="varied"
        assert cfg.get("varied",False)==((not varied if arm=="alternate" else varied) and arm!="repeat")
        assert cfg.get("prior_only",False)==(arm=="prior")
        assert cfg["locality"]==4 and not cfg["dense"] and trace["blind"]==(arm!="current")
        row = trace["records"][ep]
        scores = raw[f"trained_{arm}_{seed}"].reshape(32,1,4,4,2,2)
        assert abs(summary_rows(scores)["P"]-row["development"]["redirect_pair"])<=.005001
        if arm=="fixed":
            path = OUT/"writers"/f"{m}-{seed}.npz"
            assert sha(path)==entry["writer"]
            d,t = WIDTH[m],T[m]
            r = min(1056,16*d//t)
            with np.load(path,allow_pickle=False) as writer:
                assert set(writer.files)=={"key","gain","offset"}
                assert writer["key"].shape==(4,r)
                assert writer["gain"].shape==writer["offset"].shape==(4,d)
                assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in writer.values())
        settings.append((seed,arm))
    assert len(set(settings))==len(settings)==len(SEEDS)*len(ARMS)
    return raw,meta,dict(candidates=tables,selected=best)


def timed(m,meta,logits):
    info = read(OUT/(m+"-time.json"))
    assert info["model"]==m and len(info["measurements"])==128
    assert info["bytes"]==8*WIDTH[m] and info["decoder_positions"]==4
    t,d = T[m],WIDTH[m]
    r = min(1056,16*d//t)
    assert (info["frame_positions"],info["rank"])==(t,r)
    assert info["selector_matrix_macs"]==64*d+64*r*t+256*t+4*t*r+4*r*d
    assert info["parameters"]==64*(d+r+8)+8*d
    cost = dict(input_transform_macs=t*d*r,fixed_pool_macs=8*t*r+4*r*d,
                temporary_coordinates=t*r,writer_weights=4*r+8*d,bytes=8*d,
                positions_per_read=4,frame_coordinates_per_read=0)
    ratios,absolute,peak = {},{},{}
    rows = info["measurements"]
    assert len(info["conversions_ms"])==128
    assert sorted(row["index"] for row in rows)==list(range(128))
    baseline = np.array([r["ms"]["fixed"] for r in rows])
    for method in info["arms"]:
        t = np.array([r["ms"][method] for r in rows])
        assert t.min()>0 and np.allclose(np.percentile(t,[25,50,75]),info["quartiles"][method])
        absolute[method] = info["quartiles"][method]
        ratios[method] = float(np.median(t/baseline))
        peak[method] = float(np.median([r["peak_increment"][method] for r in rows]))/2**20
    primary = next(t for t in meta["jobs"] if t["job"]["arm"]=="fixed" and t["job"]["seed"]==17)
    assert info["file"]==primary["files"]["outputs"]["fixed"]["sha"]
    assert info["fixed_checkpoint"]==primary["files"]["checkpoint"]
    assert info["job"]==primary["job"]["name"] and info["epoch"]==primary["job"]["epoch"]
    for row in rows:
        assert sorted(row["sequence"])==sorted(info["arms"])
        assert set(row["scores"])==set(info["arms"])==set(row["ms"])==set(row["peak_increment"])
        assert row["q"]==(row["index"]%4)^2 and row["decision_order"]==(row["index"]//4)%2
    assert len({r["packet"] for r in rows})==128
    isolated = logits["pilot_isolated"].reshape(128,4,2,2)
    changes = 0
    for row in rows:
        r = isolated[row["index"],row["q"],row["decision_order"]]
        v = row["scores"]["fixed"]
        changes += int((r[1]>r[0])!=(v[1]>v[0]))
    write = np.percentile(info["conversions_ms"],[25,50,75])
    assert np.allclose(write,info["conversion_quartiles"])
    return dict(fixed_cost=cost,device=info["device"],read_ms=absolute,ratio_to_fixed=ratios,peak_MiB=peak,
                cpu_write_ms=write.tolist(),single_write_changes=info["single_write_changed"],
                timing_answer_changes=changes,parameters=info["parameters"],macs=info["selector_matrix_macs"])


def validate_screen(m,development,whole,new,old):
    screen = read(OUT/"screen.json")["models"][m]
    assert screen["estimates"]==whole
    assert screen["epoch"]==development["selected"]["epoch"]
    assert screen["recipe"]==development["selected"]["name"]
    assert screen["within_margin"]==(whole["source"]["delta_M"][0]>=-5)
    changes = []
    for j,seed in enumerate(SEEDS):
        earlier = old[f"trained_fixed_{seed}"]
        got = new["fixed"][:,j].reshape(earlier.shape)
        changes.append(flips(earlier,got))
    assert changes==screen["flips"]
    return dict(questions=1024*len(SEEDS),changed=changes,within_margin=screen["within_margin"])


def flips(a,b):
    assert a.shape==b.shape
    return int(((a[...,1]>a[...,0])!=(b[...,1]>b[...,0])).sum())


def run(split_list=SPLITS):
    source = verify_sources()
    output = dict(resampling=dict(draws=B,groups=GROUP_SEED,seeds=FIT_SEED),sources=source,models={})
    for m in MODELS:
        training,design,details = development(m)
        record = dict(development=details)
        for split in split_list:
            values,meta = get_scores(OUT/f"{m}-{split}.npz")
            validate_trials(m,split,values,meta,design)
            result = analyze(values,meta.get("strict"),design["selection"]["training"])
            w = np.arange(4)
            diagonal = values["matched"][:,:,:,w,w]
            base = values.get("development_diagonal",diagonal)
            bounds = {k:orientation_loss(base,values[k]) for k in ("fixed","current","old4","short") if k in values}
            bounds["current"] = orientation_loss(base,values["intervention"][:,:,:,:,0])
            if split=="dev":
                earlier = read(HERE.parent/"reuse/position_lock.json")[m]
                for key,arm in [("old4","optimal_time_4"),("short",earlier["winner"])]:
                    ref = earlier["table"][arm]
                    assert bounds[key]["worst"]==ref["counts"]["worst"] and bounds[key]["U"]==ref["U"]
                bounds["diagonal_changes"] = flips(base,diagonal)
                bounds["fixed_original"] = orientation_loss(diagonal,values["fixed"])
            result["bounds"] = bounds
            result["pair_changes"] = pair_changes(values)
            if split=="fresh":
                groups = read(OUT/"mixtures.json")["groups"]
                candidates = read(OUT/"parents.json")["groups"]
                result["names"] = macro(values,[candidates[r["index"]] for r in groups])
            if split=="dev":
                # The earlier go/no-go decision contained only the baseline and fixed-file columns.
                selected = {k:v for k,v in values.items() if k in ("matched","blind_original","original","old4","short","fixed")}
                screen = analyze(selected)["all"]
                record["screen"] = validate_screen(m,details,screen,values,training)
                record["timing"] = timed(m,meta,values)
            if "pilot_isolated" in values:
                changes = flips(values["pilot_isolated"],values["fixed"][:,:1])
                proof = next(t for t in meta["jobs"] if t["job"]["arm"]=="fixed" and t["job"]["seed"]==17)
                assert proof["isolated"]["changed"]==changes and proof["isolated"]["n"]==len(values["fixed"])*32
                result["isolated"] = dict(changed=changes,n=proof["isolated"]["n"],
                                          batched=summary_rows(values["fixed"][:,:1]),
                                          single_call=summary_rows(values["pilot_isolated"]))
            record[split] = result
            t = result["all"]["source"]
            print(m,split,"P %.2f [%.2f, %.2f]"%tuple(t["P"]),"delta_M %+.2f [%+.2f, %+.2f]"%tuple(t["delta_M"]),
                  "delta_P %+.2f [%+.2f, %+.2f]"%tuple(t["delta_P"]),"pass",result["all"]["passes"],flush=True)
        output["models"][m] = record
    if "fresh" in split_list:
        output["joint"] = all(record["fresh"]["all"]["passes"] for record in output["models"].values())
        output["joint_crossed"] = all(record["fresh"]["all"]["passes_crossed"] for record in output["models"].values())
        print("Fresh-source joint criterion",output["joint"],"with crossed uncertainty",output["joint_crossed"])
    return output


if __name__=="__main__":
    if not __debug__:
        sys.exit("Enable Python assertions to audit the data.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,help="write a new results file instead of comparing with the archive")
    args = p.parse_args()
    result = run()
    path = HERE/"results.json"
    if args.out:
        args.out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    else:
        assert read(path)==result
        print("Reproduced",path,sha(path))

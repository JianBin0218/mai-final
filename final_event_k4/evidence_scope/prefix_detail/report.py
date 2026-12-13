"""Join blinded transcript, property, and corroboration reviews to paired listening costs."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from component_contrasts import ci
from grade_packets import grade_key
from intake import CACHE, OUT
from shared_gate import write_fixed
from trace_cost import digest, read

MODELS = ("qwen", "dasheng", "voxtral")
ARMS = {"listen/17", "topic/17", "fact/17", "frozen/17", "frozen/23", "frozen/41"}


def index(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {r["id"]: r for r in rows}
    assert len(result) == len(rows)
    return result


def fingerprint(packet):
    return hashlib.sha256(json.dumps(packet, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def collect(models, complete=False):
    seal = read(HERE / "frozen.json")
    stamp = digest(HERE / "frozen.json")
    assert all(digest(Path(k)) == v for k, v in seal["files"].items())
    assert len(set(seal["keys"])) == len(seal["keys"]) == 39
    sample = {r["key"]: r for r in read(OUT / "sample.json")["samples"] if r["split"] == "test"}
    raw = read(CACHE / "CAP.json")
    assert digest(CACHE / "CAP.json") == read(OUT / "intake.json")["sha256"]["CAP.json"]
    contexts = index(OUT / "prefix_transfer_review.csv")
    packets = {name: {} for name in ("context", "answer", "detail")}
    results = {}
    for model in models:
        archive = HERE / (model + ".json")
        if complete:
            archive_data = read(archive)
            assert archive_data["stamp"] == stamp and archive_data["model"] == model
            assert [r["key"] for r in archive_data["rows"]] == seal["keys"]
        for i, key in enumerate(seal["keys"]):
            path = CACHE.parent / "detail_scores" / stamp / model / (key + ".json")
            if not complete and not path.exists():
                continue
            case = read(path)
            assert case["stamp"] == stamp and case["key"] == key
            if complete:
                assert case == archive_data["rows"][i]
            s = sample[key]
            n = s["turn"]
            original = raw[s["release_id"]]
            human = [[r["question"], r["answer"]] for r in original[:n]]
            question, reference = (original[n][v] for v in ("question", "answer"))
            result = dict(stratum=s["stratum"], baseline=case["baseline"], checkpoint=digest(path), arms={})
            assert set(case["conditions"]) == {"brief", "detail"}
            context_ids = [grade_key("context", original=human, actual=trace["history"], question=question)[0][:16]
                           for trace in case["conditions"].values()]
            contexts_locked = all(k in contexts for k in context_ids)
            for condition, trace in case["conditions"].items():
                actual = trace["history"]
                assert [q for q, _ in actual] == [q for q, _ in human]
                context, item = grade_key("context", original=human, actual=actual, question=question)
                assert packets["context"].get(context[:16], item) == item
                packets["context"][context[:16]] = item
                review = contexts.get(context[:16])
                writes = trace["writes"]
                assert len(writes) == n and sum(r["encoded"] for r in writes) == 1
                row = dict(context=context[:16], writes={k: sum(r[k] for r in writes) for k in ("ms","encoded","bytes","tokens")}, turns=n, finals={})
                for r in trace["finals"]:
                    method = f"{r['arm']}/{r['seed']}"
                    assert method not in row["finals"] and r["encoded"] == (r["action"] == "read")
                    packet = dict(question=question, reference=reference, candidate=r["reply"])
                    answer = fingerprint(packet)
                    if contexts_locked:
                        packets["answer"][answer] = packet
                    detail_id = None
                    if contexts_locked and review["prior"] == "supported" and r["action"] == "reuse":
                        assert all(1 <= j <= n for j in r["facts"])
                        cited = [[j, *actual[j-1]] for j in r["facts"]]
                        packet = dict(question=question, cited=cited, emitted=r["reply"], original=human, reference=reference)
                        detail_id = fingerprint(packet)
                        packets["detail"][detail_id] = packet
                    row["finals"][method] = dict(answer=answer, detail=detail_id, action=r["action"], facts=r["facts"],
                                                 encoded=int(r["encoded"]), ms=r["ms"])
                assert set(row["finals"]) == ARMS
                result["arms"][condition] = row
            results[model, key] = result
    return seal, packets, results


def labels():
    return dict(context=index(OUT/"prefix_transfer_review.csv"), answer=index(OUT/"prefix_answer_review.csv"),
                detail=index(HERE/"detail_review.csv"))


def metrics(row, method, reviews, alternatives):
    ctx = reviews["context"][row["context"]]
    proof = {int(x) for x in ctx["rows"].split("+") if x}
    supported = ctx["prior"] == "supported"
    assert supported == bool(proof)
    final = row["finals"][method]
    reuse = final["action"] == "reuse"
    cites = set(final["facts"])
    cited = supported and reuse and any(p <= cites for p in [proof, *alternatives[row["context"]]])
    grade = reviews["answer"][final["answer"]]["grade"]
    assert grade in ("agrees", "unclear", "conflicts", "nonanswer")
    d = reviews["detail"][final["detail"]]["grade"] if final["detail"] else None
    assert d in (None, "corroborated", "contradicted", "unverified", "no_specific_detail")
    return dict(compatible=int(ctx["context"]=="compatible"), supported=int(supported), reads=final["encoded"],
                reuse=int(reuse), unsupported_reuse=int(reuse and not cited), cited_reuse=int(cited),
                observer_agreement=int(grade=="agrees"), observer_conflict=int(grade=="conflicts"),
                cited_corroborated=int(cited and d=="corroborated"), cited_contradicted=int(cited and d=="contradicted"),
                cited_unverified=int(cited and d=="unverified"), cited_no_specific_detail=int(cited and d=="no_specific_detail"),
                final_ms=final["ms"], session_ms=final["ms"]+row["writes"]["ms"], **{"prior_"+k:v for k,v in row["writes"].items()})


def policy_metrics(row, method, reviews, alternatives):
    if method != "frozen/mean":
        return metrics(row, method, reviews, alternatives)
    rows = [metrics(row, "frozen/"+str(seed), reviews, alternatives) for seed in (17,23,41)]
    return {name:mean(r[name] for r in rows) for name in rows[0]}


def replication(results, model, keys):
    rows = [results[model,key]["baseline"] for key in keys]
    return dict(identical_complete_prefixes=sum(r["same_prefix"] for r in rows), recordings=len(rows),
                identical_earlier_replies=sum(r["same_replies"] for r in rows), earlier_replies=sum(r["prior_count"] for r in rows),
                identical_final_replies=sum(r["same_final"] for r in rows), final_replies=len(ARMS)*len(rows))


def main(args):
    models = [args.model] if args.model else MODELS
    seal, packets, results = collect(models, args.mode=="report")
    reviews = labels()
    if args.mode != "report":
        pending = sorted(set(packets[args.mode])-set(reviews[args.mode]))
        print(len(pending), "pending packets")
        for k in pending[args.start:args.start+args.limit]:
            print(k, json.dumps(packets[args.mode][k], ensure_ascii=False))
        return
    alternatives = defaultdict(list)
    with (OUT/"prefix_alternative_evidence.csv").open() as stream:
        for a in csv.DictReader(stream):
            if a["id"] in packets["context"]:
                j = int(a["rows"])
                assert packets["context"][a["id"]]["actual"][j-1][1] == a["reply"]
                alternatives[a["id"]].append({j})
    with (HERE/"alternative_proofs.csv").open() as stream:
        for a in csv.DictReader(stream):
            if a["id"] in packets["context"]:
                turns = [int(j) for j in a["rows"].split("+")]
                actual = packets["context"][a["id"]]["actual"]
                assert len(set(turns)) == len(turns) and all(1 <= j <= len(actual) for j in turns)
                assert [actual[j-1][1] for j in turns] == json.loads(a["replies"])
                alternatives[a["id"]].append(set(turns))
    for model in models:
        model_packets = packets if len(models) == 1 else collect([model], True)[1]
        locked = {t:{k:reviews[t][k] for k in sorted(items)} for t,items in model_packets.items()}
        groups = {}
        for cohort, keys in seal["cohorts"].items():
            group = {}
            for method in sorted(ARMS | {"frozen/mean"}):
                pairs = []
                for k in keys:
                    case = results[model,k]
                    values = {c:policy_metrics(r,method,reviews,alternatives) for c,r in case["arms"].items()}
                    pairs.append(dict(key=k,stratum=case["stratum"],**values))
                estimates = {}
                for metric in pairs[0]["brief"]:
                    diff = defaultdict(list)
                    for p in pairs:
                        diff[p["stratum"]].append(p["detail"][metric]-p["brief"][metric])
                    bounds = ci(diff)
                    totals = {c:sum(p[c][metric] for p in pairs) for c in ("brief","detail")}
                    estimates[metric] = dict(totals=totals, mean_change=(totals["detail"]-totals["brief"])/len(keys),
                                              paired_interval=list(map(float,bounds)))
                group[method] = estimates
            groups[cohort] = group
        write_fixed(HERE/(model+"_report.json"), dict(model=model,archive=digest(HERE/(model+".json")),groups=groups,
                     replication={c:replication(results,model,keys) for c,keys in seal["cohorts"].items()},
                     cases={k:results[model,k] for k in seal["keys"]}, labels=locked))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("context","answer","detail","report"))
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--limit",type=int,default=20)
    main(p.parse_args())

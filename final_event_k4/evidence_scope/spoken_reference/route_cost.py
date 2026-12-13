"""Measure the frozen decision on held-out prefixes without any next-turn input."""
import os
import statistics
import time
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from transfer_eval import FactReader, predict, read, fixed, sha, torch

@torch.inference_mode()
def run():
    frozen=read(D/"transfer_results.json")["rows"]
    src=read(D/"transfer_sample.json")["rows"]
    torch.set_num_threads(2)
    model=FactReader("cpu")
    predict(model,[],dict(text="What did you say?"))
    costs={}
    for row in src:
        k=row["key"]
        if k not in frozen:continue
        start=time.perf_counter_ns()
        decision=predict(model,row["prior"],row["query"])
        costs[k]=(time.perf_counter_ns()-start)/1e6
        assert decision==frozen[k]["route"]
    assert set(costs)==set(frozen)
    obj=dict(decision_sha=sha(D/"transfer_results.json"),script_sha=sha(Path(__file__)),threads=torch.get_num_threads(),
             cpus=sorted(os.sched_getaffinity(0)),ms=costs,median_ms=statistics.median(costs.values()),
             mean_ms=statistics.mean(costs.values()))
    if not (D/"route_cost.json").exists():fixed(D/"route_cost.json",obj)
    print(obj["median_ms"],len(costs))

if __name__=="__main__":run()

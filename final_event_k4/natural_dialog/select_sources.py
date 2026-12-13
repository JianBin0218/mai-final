import sys, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path("final_event_k4")
OUT = ROOT / "natural_dialog"
sys.path.insert(0, str((ROOT / "adaptive_route").resolve()))
import importlib.util

spec = importlib.util.spec_from_file_location(
    "balanced_sources", ROOT / "adaptive_route/prepare.py"
)
sampler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampler)
select, download = sampler.select, sampler.download
prior = json.loads((ROOT / "adaptive_route/manifest.json").read_text())
rows, coverage = select(
    additional=prior, random_seed=20261224, max_groups=24, max_class=3
)
dev = rows
d = ROOT / "cache/confirm"
items = json.loads((d / "eval_files.json").read_text())
tree = {Path(v["path"]).stem: (v["size"], v["lfs"]["oid"]) for v in items}
info = json.loads((d / "eval_clips_info_FSD50K.json").read_text())
remaining = 24 - len(dev) // 4
extra, _ = select(
    additional=prior + dev,
    random_seed=20261225,
    max_groups=remaining,
    max_class=3,
    catalog=(tree, info, d / "eval.csv"),
    start_counts=dev[::4],
)
for c in dev:
    c["subset"] = "dev"
for c in extra:
    c["group"] += len(dev) // 4
    c.update(subset="eval", path=str(d / "audio" / (c["id"] + ".wav")))
rows = dev + extra
p = OUT / "pool.json"
data = json.dumps(rows, indent=2) + "\n"
if p.exists():
    assert p.read_text() == data
else:
    p.write_text(data)
print([(v["group"], v["wlabel"], v["tlabel"]) for v in rows[::4]], flush=True)
from prepare import get_audio

with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(download, dev))
    list(pool.map(get_audio, extra))

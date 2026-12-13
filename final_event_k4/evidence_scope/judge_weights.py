"""Fetch the independent Phi-4 adjudicator. Large downloads resume at verified offsets."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json

import requests
from intake import CACHE, OUT

REPO = "microsoft/phi-4"
REV = "2db69c1c3e91a05d2c64a3185acfbaf36f744e25"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"


def download(row):
    name = row["path"]
    path = CACHE.parent/"text/phi4"/name
    tmp = path.with_suffix(path.suffix+".part")
    path.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(4):
        try:
            if not path.exists() and (not tmp.exists() or tmp.stat().st_size < row["size"]):
                start = tmp.stat().st_size if tmp.exists() else 0
                headers = {"Range":f"bytes={start}-"} if start else {}
                with requests.get(BASE+name,params={"offset":start},headers=headers,stream=True,timeout=(15,90)) as response:
                    response.raise_for_status()
                    if start and response.status_code==206:
                        assert response.headers["Content-Range"].startswith(f"bytes {start}-")
                        mode="ab"
                    else:
                        assert response.status_code==200
                        mode="wb"
                    with tmp.open(mode) as out:
                        for block in response.iter_content(1024*1024):
                            out.write(block)
            source = path if path.exists() else tmp
            assert source.stat().st_size == row["size"]
            digest = sha256() if "lfs" in row else sha1(f"blob {row['size']}\0".encode())
            with source.open("rb") as f:
                while block:=f.read(1024*1024):
                    digest.update(block)
            expected=row["lfs"]["oid"] if "lfs" in row else row["oid"]
            if digest.hexdigest()!=expected:
                if not path.exists():tmp.unlink(missing_ok=True)
                raise ValueError("Unexpected object hash: "+name)
            if not path.exists():tmp.replace(path)
            print("Verified",name,flush=True)
            return name,expected
        except (requests.RequestException,AssertionError,ValueError):
            if attempt==3:raise


def main():
    rep=requests.get(f"https://huggingface.co/api/models/{REPO}/tree/{REV}",timeout=30)
    rep.raise_for_status()
    entries=[x for x in rep.json() if "/" not in x["path"] and x["path"].endswith((".safetensors",".json",".txt",".jinja"))]
    with ThreadPoolExecutor(3) as pool:
        records=dict(pool.map(download,entries))
    index=json.loads((CACHE.parent/"text/phi4/model.safetensors.index.json").read_text())
    assert set(index["weight_map"].values())<=records.keys()
    (OUT/"judge_weights.json").write_text(json.dumps(dict(repository=REPO,revision=REV,objects=records),indent=2)+"\n")


if __name__=="__main__":
    main()


"""Fetch pinned public text-only checkpoints; verify LFS or git object identities."""
from hashlib import sha1, sha256
import json
from pathlib import Path
import requests
from intake import CACHE, OUT

MODELS = {
    "qnli": ("cross-encoder/qnli-distilroberta-base", "7dd04ee0a6040c06fb381ad7edcb8585f4d937fd"),
    "flan": ("google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"),
}
FILES = {"config.json","special_tokens_map.json","tokenizer.json","tokenizer_config.json",
         "merges.txt","vocab.json","spiece.model","model.safetensors","generation_config.json"}


def main():
    inventory = {}
    for key,(repo,rev) in MODELS.items():
        path=CACHE.parent/"text"/key
        path.mkdir(parents=True,exist_ok=True)
        api=requests.get(f"https://huggingface.co/api/models/{repo}/tree/{rev}",timeout=30)
        api.raise_for_status()
        hashes={}
        for row in api.json():
            name=row["path"]
            if name not in FILES:
                continue
            dest=path/name
            for attempt in range(3):
                try:
                    if not dest.exists():
                        tmp=dest.with_suffix(".part")
                        with requests.get(f"https://huggingface.co/{repo}/resolve/{rev}/{name}",stream=True,timeout=(12,90)) as r:
                            r.raise_for_status()
                            with tmp.open("wb") as out:
                                for block in r.iter_content(1024**2):
                                    out.write(block)
                        actual=tmp
                    else:
                        actual=dest
                    assert actual.stat().st_size==row["size"]
                    digest=sha256() if "lfs" in row else sha1(b"blob "+str(row["size"]).encode()+b"\0")
                    with actual.open("rb") as f:
                        while block:=f.read(1024**2):
                            digest.update(block)
                    assert digest.hexdigest()==(row["lfs"]["oid"] if "lfs" in row else row["oid"])
                    if actual!=dest:actual.replace(dest)
                    hashes[name]=digest.hexdigest()
                    break
                except (AssertionError,requests.RequestException):
                    if attempt==2 or dest.exists():raise
        assert {"model.safetensors","config.json","tokenizer.json"} <= hashes.keys()
        inventory[key]=dict(repo=repo,revision=rev,objects=hashes)
        print("Verified",repo,flush=True)
    (OUT/"text_weights.json").write_text(json.dumps(inventory,indent=2)+"\n")


if __name__=="__main__":
    main()


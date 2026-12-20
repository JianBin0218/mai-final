"""Replace local GPU identifiers with hashes before locking and distributing fits.

This changes only the device metadata on one training record at a time. The
caller uses separate design locks and score checksums for reproduction.
"""
from collections import Counter
from hashlib import sha256
import re
import sys
from mix_design import ROOT, get_scores, read
from sources import save


def scrub(path,write):
    data=read(path)
    rows=data["devices"] if "devices" in data else [data]
    changed=False
    for row in rows:
        if "uuid" in row:
            assert write and not (ROOT/"lock.json").exists(),path
            uid=row.pop("uuid")
            assert re.fullmatch("GPU-[0-9a-fA-F-]{36}",uid)
            assert "device_sha256" not in row
            row["device_sha256"]=sha256(uid.encode("ascii")).hexdigest()
            changed=True
        assert re.fullmatch("[0-9a-f]{64}",row["device_sha256"])
    if changed:
        before=read(path)
        def contents(x):
            return {k:v for k,v in x.items() if k not in ("devices","device_sha256","uuid")}
        assert contents(before)==contents(data)
        if "devices" in before:
            assert list(map(contents,before["devices"]))==list(map(contents,rows))
        save(path,data)
    assert get_scores(path.with_suffix(".npz"))[1]==data
    return [(r["device"],r["device_sha256"]) for r in rows]


if __name__=="__main__":
    mode,=sys.argv[1:]
    assert mode in ("scrub","check")
    files=sorted(p for source in (ROOT,ROOT/"between") for pattern in ("*/init-*.json","*/early*.json")
                 for p in source.glob(pattern))
    entries=Counter(item for path in files for item in scrub(path,mode=="scrub"))
    assert files and entries
    print(len(files),"fit or initialization records,",len(entries),"distinct devices")

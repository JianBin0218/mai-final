from concurrent.futures import ThreadPoolExecutor
import sys
from common import OUT, PREV, ROOT, bind, sha, read, save

sys.path.insert(0, str((ROOT / "opus_confirm").resolve()))
from encode import encode


def main():
    clips = bind()
    files = [
        PREV / "weights.json",
        PREV / "routing.py",
        ROOT / "split_store/router.py",
        ROOT / "polarity_transfer/forms.py",
        ROOT / "route_replication/policy.py",
        OUT / "dialogues.txt",
        OUT / "protocol.txt",
        OUT / "common.py",
        OUT / "pool.json",
    ]
    assert (
        sha(files[0])
        == "6acd0471a41dd3f455b2a192fa7aab5f38dcb71172e5a1f7b2d8aaa3b7f13609"
    )
    assert (
        sha(files[1])
        == "d8ebe4d679c2541195d668810d6990a0452233de439f09a68cfd6c826caf77a0"
    )
    for file, obj in [
        ("manifest.json", clips),
        ("frozen.json", {str(p): sha(p) for p in files}),
    ]:
        if (OUT / file).exists():
            assert read(OUT / file) == obj
        else:
            save(OUT / file, obj)
    if not (OUT / "streams.json").exists():
        with ThreadPoolExecutor(max_workers=3) as pool:
            data = dict(pool.map(encode, clips))
        save(OUT / "streams.json", data)
    print(
        "frozen",
        len(clips),
        "conversations",
        sum(len(c["turns"]) for c in clips),
        "follow-ups",
    )


if __name__ == "__main__":
    main()

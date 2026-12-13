"""Recover sealed Ogg bytes including the serial originally assigned by libsndfile."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

D = Path("final_event_k4/context_transfer")
sys.path.insert(0, str((D.parent / "opus_confirm").resolve()))
import encode as codec


def crc_entry(byte):
    value = byte << 24
    for _ in range(8):
        value = ((value << 1) ^ (0x04C11DB7 if value >> 31 else 0)) & 0xFFFFFFFF
    return value


TABLE = [crc_entry(i) for i in range(256)]


def restore_serial(blob, serial):
    data = bytearray(blob)
    offset = 0
    while offset < len(data):
        assert data[offset:offset + 4] == b"OggS"
        segments = data[offset + 26]
        payload = offset + 27 + segments
        end = payload + sum(data[offset + 27:payload])
        assert end <= len(data)
        data[offset + 14:offset + 18] = serial
        data[offset + 22:offset + 26] = bytes(4)
        crc = 0
        for byte in memoryview(data)[offset:end]:
            crc = ((crc << 8) & 0xFFFFFFFF) ^ TABLE[(crc >> 24) ^ byte]
        data[offset + 22:offset + 26] = crc.to_bytes(4, "little")
        offset = end
    return data


def main(destination):
    clips = json.loads((D / "manifest.json").read_text())
    manifest = json.loads((D / "streams.json").read_text())
    serials = json.loads((D / "ogg_serials.json").read_text())
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=D.parent / "tmp") as scratch:
        codec.CACHE = Path(scratch)
        (codec.CACHE / "streams").mkdir()
        def restore(clip):
            cid = clip["id"]
            def path(arm):
                return destination / f"{cid}-{arm}.ogg"
            missing = [arm for arm in manifest[cid] if not path(arm).exists()]
            if missing:
                codec.encode(clip)
            for arm, metadata in manifest[cid].items():
                target = path(arm)
                if arm in missing:
                    blob = (codec.CACHE / "streams" / target.name).read_bytes()
                    corrected = restore_serial(blob, bytes.fromhex(serials[cid][arm]))
                    assert sha256(corrected).hexdigest() == metadata["sha256"], target
                    temp = target.with_suffix(".part")
                    temp.write_bytes(corrected)
                    temp.replace(target)
                assert sha256(target.read_bytes()).hexdigest() == metadata["sha256"], target
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(restore, clips))
    print(f"Verified both original sealed streams for each of {len(clips)} windows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=codec.CACHE / "streams")
    main(parser.parse_args().destination)


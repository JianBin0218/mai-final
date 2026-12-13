"""Read individual members of the official archive and decode the entire soundtrack."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import wave
from zipfile import ZipFile
import zlib

import requests
from intake import CACHE, OUT

URL = "https://ai2-public-datasets.s3.us-west-2.amazonaws.com/charades/Charades_v1_480.zip"
ETAG = '"d37c91565b08ce1f432a46e11351751e-1948"'
SIZE = 16339546533
STATE = threading.local()
sys.path.insert(0, str((CACHE.parent / "deps").resolve()))
import imageio_ffmpeg


def fetch(start, size):
    if size == 0:
        return b""
    end = start + size - 1
    assert 0 <= start <= end < SIZE and size < 100 * 1024 ** 2
    if not hasattr(STATE, "session"):
        STATE.session = requests.Session()
    for attempt in range(3):
        try:
            # A range-specific query also keeps shared HTTP caches from conflating responses.
            with STATE.session.get(URL, params={"range": f"{start}-{end}"},
                                   headers={"Range": f"bytes={start}-{end}", "If-Match": ETAG},
                                   stream=True, timeout=(10, 55)) as r:
                r.raise_for_status()
                assert r.status_code == 206 and r.headers["ETag"] == ETAG
                assert r.headers["Content-Range"] == f"bytes {start}-{end}/{SIZE}"
                data = r.content
                assert len(data) == size
                return data
        except (requests.RequestException, AssertionError):
            if attempt == 2:
                raise


class IndexReader(io.RawIOBase):
    def __init__(self):
        self.offset = 0
        self.tail_start = SIZE - 65557
        self.tail = fetch(self.tail_start, SIZE - self.tail_start)

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, SIZE)[whence] + offset
        return self.offset

    def tell(self):
        return self.offset

    def read(self, n=-1):
        start = self.offset
        n = SIZE - start if n < 0 else min(n, SIZE - start)
        self.offset += n
        if start >= self.tail_start:
            return self.tail[start - self.tail_start:self.offset - self.tail_start]
        return fetch(start, n)


def decode(vid, info, dest, exe):
    wav = dest / (vid + ".wav")
    meta = dest / (vid + ".json")
    if meta.exists():
        row = json.loads(meta.read_text())
        assert row["wav_sha256"] == sha256(wav.read_bytes()).hexdigest()
        assert row["member"] == info.filename and row["crc32"] == info.CRC and row["etag"] == ETAG
        return row
    # Filename and extra fields precede the compressed payload in each local ZIP header.
    header = fetch(info.header_offset, 30)
    assert header[:4] == b"PK\x03\x04"
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    data = fetch(info.header_offset + 30, name_len + extra_len + info.compress_size)
    assert data[:name_len].decode() == info.filename
    blob = data[name_len + extra_len:]
    assert info.compress_type in (0, 8)
    video = zlib.decompress(blob, -15) if info.compress_type == 8 else blob
    assert len(video) == info.file_size and zlib.crc32(video) == info.CRC
    # Original MP4s may have their metadata at the end and require a seekable input.
    temp = dest / (vid + ".mp4.part")
    temp.write_bytes(video)
    try:
        p = subprocess.run([exe, "-v", "error", "-nostdin", "-threads", "1", "-i", str(temp),
                            "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-threads", "1",
                            "-f", "s16le", "pipe:1"], capture_output=True)
        if p.returncode and b"matches no streams" in p.stderr:
            return dict(video=vid, member=info.filename, crc32=info.CRC, etag=ETAG, status="no_audio")
        p.check_returncode()
        pcm = p.stdout
        assert pcm and len(pcm) % 2 == 0
        part = dest / (vid + ".wav.part")
        with wave.open(str(part), "wb") as target:
            target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            target.writeframes(pcm)
        os.replace(part, wav)
        row = dict(video=vid, member=info.filename, crc32=info.CRC, etag=ETAG, status="decoded",
                   samples=len(pcm)//2, silent=not any(pcm), source_sha256=sha256(video).hexdigest(),
                   wav_sha256=sha256(wav.read_bytes()).hexdigest(), path=str(wav))
        part = meta.with_suffix(".part")
        part.write_text(json.dumps(row) + "\n")
        os.replace(part, meta)
        return row
    finally:
        temp.unlink(missing_ok=True)


def main(split):
    samples = json.loads((OUT / "sample.json").read_text())["samples"]
    chosen = [r["video"] for r in samples if split == "all" or r["split"] == split]
    dest = CACHE.parent / "audio"
    dest.mkdir(exist_ok=True)
    with ZipFile(IndexReader()) as f:
        media = {Path(x.filename).stem: x for x in f.infolist() if x.filename.lower().endswith(".mp4")}
    assert set(chosen) <= media.keys()
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(lambda key: decode(key, media[key], dest, exe), chosen))
    out = OUT / ("media_" + split + ".json")
    out.write_text(json.dumps(dict(url=URL, etag=ETAG, ffmpeg=imageio_ffmpeg.get_ffmpeg_version(),
                                   clips=result), indent=2) + "\n")
    print("Verified", len(result), "source videos,", sum(r["status"] == "decoded" for r in result), "complete soundtracks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["all", "dev", "test"])
    main(parser.parse_args().split)


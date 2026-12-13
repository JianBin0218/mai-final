"""Describe the recovered waveform independently of human answers and model output."""
import wave
from pathlib import Path
import numpy as np
from select_pairs import HERE, read, fixed, digest


def measure(row):
    path=Path(row["path"])
    assert digest(path)==row["wav_sha256"]
    with wave.open(str(path),"rb") as f:
        assert f.getparams()[:3]==(1,2,16000)
        pcm=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2")
    assert len(pcm)==row["samples"] and (not pcm.any())==row["silent"]
    signal=pcm.astype("float64")/32768
    squares=np.add.reduceat(signal**2,np.arange(0,len(pcm),1600))
    sizes=np.minimum(1600,len(pcm)-np.arange(0,len(pcm),1600))
    rms=np.sqrt(squares/sizes)
    def db(x):
        return float(20*np.log10(x)) if x>0 else None
    return dict(video=row["video"],seconds=len(pcm)/16000,exact_zero=row["silent"],
                peak_dbfs=db(np.abs(signal).max()),frame_rms_p95_dbfs=db(np.quantile(rms,.95)),
                fraction_100ms_rms_above_minus50=float(np.mean(rms>10**(-50/20))))


def main():
    panel=read(HERE/"panel.json")
    media=read(HERE/"media.json")
    assert media["panel_sha"]==digest(HERE/"panel.json")
    waves={x["video"]:measure(x) for x in media["clips"] if x["status"]=="decoded"}
    pairs=[]
    for p in panel["pairs"]:
        if not all(c["video"] in waves for c in p["cases"]):
            continue
        no,yes=[waves[c["video"]] for c in p["cases"]]
        def level(x):
            return float("-inf") if x["frame_rms_p95_dbfs"] is None else x["frame_rms_p95_dbfs"]
        pairs.append(dict(id=p["id"],kind=p["kind"],negative=no,positive=yes,
                          positive_higher_rms=level(yes)>level(no)))
    fixed(HERE/"signal.json",dict(media_sha=digest(HERE/"media.json"),pairs=pairs))
    sounds=[p for p in pairs if p["kind"]=="sound"]
    print(len(pairs),"complete pairs;",sum(p["negative"]["exact_zero"] for p in sounds),"/",len(sounds),
          "negative observer sound clips exactly zero;",sum(p["positive_higher_rms"] for p in sounds),
          "positive clips with higher 95th-percentile RMS.")


if __name__=="__main__":
    main()

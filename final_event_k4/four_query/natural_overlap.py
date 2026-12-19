"""Additional check for exactly shared model inputs and gross shifted copies, without a reader."""
import argparse
from pathlib import Path
from math import gcd
import hashlib
import json
import numpy as np
from scipy.signal import butter, correlate, resample_poly, sosfiltfilt
from scipy.fft import rfft,irfft
import soundfile as sf

K = Path("final_event_k4")
Q = K/"four_query"
N = Q/"evidence/natural"
RESULTS = N/"overlap.json"
rate = 512
width = 32768
minimum = rate*8

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def mono(path):
    v,hz = sf.read(path,dtype="float32",always_2d=True)
    v = v.mean(1)
    d = gcd(hz,16000)
    return resample_poly(v,16000//d,hz//d).astype(np.float32)

def reduce(v):
    y = resample_poly(v,4,125)
    # Avoid the first and last quarter-second. A single large transient
    # otherwise dominates correlation across several unrelated recordings.
    x = np.diff(y[128:-128])
    pad = (-len(x)) % 128
    frame = np.pad(x,(0,pad)).reshape(-1,128)
    rms = np.sqrt(np.mean(frame.astype(float)**2,axis=1,keepdims=True))
    floor = max(np.sqrt(np.mean(rms**2))*.02,1.e-12)
    x = (frame/np.maximum(rms,floor)).clip(-3,3).reshape(-1)[:len(x)].astype(np.float32)
    scale = np.sqrt(np.sum(x.astype(float)**2))
    assert scale>1.e-9
    x /= scale
    assert 0 < len(x) < width//2
    return x

def stats(v):
    return np.concatenate([[0.],np.cumsum(v.astype(float)**2)])

def peak(a,b,corr):
    n,m = len(a)-1,len(b)-1
    # Positive lag denotes that the first signal is the later one.
    lags = np.arange(minimum-m,n-minimum+1)
    if not len(lags):
        return (0.,0)
    ex = a[np.minimum(n,m+lags)]-a[lags.clip(min=0)]
    ey = b[np.minimum(m,n-lags)]-b[(-lags).clip(min=0)]
    r = np.abs(corr[lags])/np.sqrt((ex*ey).clip(min=1.e-16))
    r[(ex < .05)|(ey < .05)] = 0
    at = int(np.argmax(r))
    return float(r[at]),int(lags[at])

def test():
    rng=np.random.default_rng(19)
    x=rng.normal(size=9000).astype(np.float32)
    x/=np.linalg.norm(x)
    y=-x[374:8000]
    for a,b,target in ((x,y,374),(y,x,-374)):
        v,lag=peak(stats(a),stats(b),irfft(rfft(a,width)*rfft(b,width).conj(),width))
        assert lag==target and abs(v-1)<1.e-5

    v=rng.normal(size=17*16000).astype(np.float32)
    a,b=reduce(v),reduce(-.7*v[25000:219000])
    val,lag=peak(stats(a),stats(b),irfft(rfft(a,width)*rfft(b,width).conj(),width))
    assert lag==800 and val>.97

def recheck(left,right):
    """Recheck the strongest low-band match in a different frequency range.
    Limit large transients and remove the 120 Hz tone visible in several recordings.
    This is a diagnostic for shifted copies and cannot certify independent recording.
    """
    sos = butter(4,350,fs=16000,output="sos",btype="highpass")
    a,b = (sosfiltfilt(sos,mono(r["path"]))[4000:-4000] for r in (left,right))
    a,b = (x.clip(-np.std(x)*3,np.std(x)*3) for x in (a,b))
    c = correlate(a,b,method="fft")
    lags = np.arange(8*16000-len(b),len(a)-8*16000+1)
    ax,by = stats(a),stats(b)
    ex = ax[np.minimum(len(a),len(b)+lags)]-ax[lags.clip(min=0)]
    ey = by[np.minimum(len(b),len(a)-lags)]-by[(-lags).clip(min=0)]
    return float(np.max(np.abs(c[lags+len(b)-1])/np.sqrt(ex*ey)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    test()
    inputs = read(N/"audio.json")["files"]
    rows = [(stage,inputs[r["key"]]) for stage in ("recordings","support")
            for r in read(N/"sources.json")[stage]]
    for stage in ("field","crowd","reply_inputs"):
        rows.extend((stage,r) for r in read(K/"reuse"/(stage+".json"))["recordings"])
    assert len(rows)==1209
    fingerprints = []
    spectra = np.empty((len(rows),width//2+1),dtype=np.complex64)
    norms=[]
    for i,(stage,r) in enumerate(rows):
        path=Path(r["path"])
        assert sha(path)==r["wave"]
        v=mono(path)
        fingerprints.append(hashlib.sha256(v.astype("<f4").tobytes()).hexdigest())
        x=reduce(v)
        spectra[i]=rfft(x,width)
        norms.append(stats(x))
        if (i+1)%200==0:
            print("checked 16k inputs",i+1,flush=True)
    assert len(set(fingerprints[:100]))==100
    assert not set(fingerprints[:100]) & set(fingerprints[100:])
    print("no shared model inputs",len(rows),flush=True)
    count=0
    largest={}
    for i in range(100):
        for left in range(i+1,len(rows),32):
            x=irfft(spectra[i,None]*spectra[left:left+32].conj(),n=width,axis=1)
            for j,c in enumerate(x,left):
                group,r=rows[j]
                val,lag=peak(norms[i],norms[j],c)
                count+=1
                if group not in largest or val>largest[group]["correlation"]:
                    largest[group]=dict(correlation=val,target=rows[i][1]["key"],other=r["key"],lag=lag)
        if (i+1)%20==0:
            print("checked pairs",count,flush=True)
    assert count==115850
    table = {(stage,r["key"]):r for stage,r in rows}
    for group,item in largest.items():
        item["highpass"] = recheck(table["recordings",item["target"]],table[group,item["other"]])
    print(largest,flush=True)
    doc=dict(selection=sha(N/"audio.json"),script=sha(Path(__file__)),pairs=count,rate=rate,minimum=minimum,
             exact_conflicts=0,maxima=largest,input_hashes=fingerprints)
    if args.save and not RESULTS.exists():
        RESULTS.write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    prior=read(RESULTS)
    for group,item in largest.items():
        for stat in ("correlation","highpass"):
            assert abs(item[stat]-prior["maxima"][group][stat])<1.e-5
            item[stat]=prior["maxima"][group][stat]
    assert prior==doc
    print("Verified additional waveform check",sha(RESULTS))


if __name__=="__main__":
    assert __debug__
    main()

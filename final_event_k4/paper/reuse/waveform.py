"""The first two sequential mixtures, with fixed 50-ms RMS bins. CPU, no dependencies beyond NumPy."""
from pathlib import Path
import sys,wave,json,hashlib
import numpy as np
from first import A,S,K

output=S/'waveform.json'


def example():
    return json.loads((A/'rendered.json').read_text())['familiar'][0]['clips'][::2][:2]


def encode():
    bins=[]
    for clip in example():
        p=S.parents[2]/clip['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==clip['wave']
        with wave.open(str(p)) as wav:
            assert (wav.getsampwidth(),wav.getnchannels(),wav.getframerate())==(2,1,44100)
            x=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(np.float64)/32768.
        levels=np.sqrt(np.mean(x.reshape(205,2205)**2,axis=1))
        bins.append(dict(id=clip['wave'],rms=levels.tolist()))
    assert bins[0]['rms'][:105]==bins[1]['rms'][:105]
    if output.is_file():
        assert json.loads(output.read_text())==bins
    else:
        output.write_text(json.dumps(bins,indent=2)+'\n')


def figure():
    bins=json.loads(output.read_text())
    assert [v['id'] for v in bins]==[c['wave'] for c in example()]
    u=np.array([r['rms'] for r in bins])
    assert u.shape==(2,205) and np.all(u>=0) and (u[:,100:105]==0).all()
    u=11.9*np.sqrt(u/u.max())
    lines=[]
    for j,row in enumerate(u):
        center=40*j
        for i,v in enumerate(row):
            if not v:continue
            color='navy' if i<100 else 'teal' if not j else 'orange'
            x=i*1.50
            lines.append(fr'\draw[{color},line width=.96mm] ({x:.2f},{center-v:.3f})--({x:.2f},{center+v:.3f});')
    (S/'waveform_rows.tex').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    if '--audio' in sys.argv:encode()
    figure()

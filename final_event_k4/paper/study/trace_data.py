"""Save a compact envelope of the historical example. Only needed with the local audio."""
from pathlib import Path
import hashlib
import json
import numpy as np
import soundfile as sf

folder=Path(__file__).resolve().parent
root=Path('final_event_k4')
p=root/'clips/test-00-02.wav'
wave=hashlib.sha256(p.read_bytes()).hexdigest()
assert wave==json.loads((root/'waveform_sha256.json').read_text())['esc'][str(p)]
x,sr=sf.read(p)
assert sr==44100 and len(x)==452025
peak=[round(float(abs(y).max()),5) for y in np.array_split(x,164)]
info=dict(audio=str(p),sha256=wave,peaks=peak)
(folder/'envelope.json').write_text(json.dumps(info,indent=2)+'\n')

"""Integration checks against a running localhost service (explicit opt-in)."""
import io
import json
from pathlib import Path
import requests
import numpy as np
import soundfile as sf

base='http://127.0.0.1:8000'
def main():
    assert requests.get(base+'/health',timeout=10).json()['checkpoint_available']
    assert requests.get(base+'/',timeout=10).status_code==200
    invalid=requests.post(base+'/api/protect',files={'file':('bad.wav',b'not audio')},timeout=15)
    assert invalid.status_code==400, invalid.text
    b=io.BytesIO(); sf.write(b,np.zeros(16000,dtype=np.float32),16000,format='WAV')
    silent=requests.post(base+'/api/protect',files={'file':('silent.wav',b.getvalue())},timeout=30)
    assert silent.status_code==400, silent.text
    p=Path(__file__).resolve().parents[1]/'demo/sample.wav'
    with p.open('rb') as f:
        result=requests.post(base+'/api/protect',files={'file':('sample.wav',f,'audio/wav')},timeout=120)
    assert result.status_code==200,result.text
    d=result.json()
    assert 0<d['duration']<=30 and np.isfinite(d['snr_db'])
    assert len(d['waves'])==2 and all(len(x)==240 for x in d['waves'])
    for key in ['original','protected']:
        r=requests.get(base+d[key],timeout=10); assert r.status_code==200
        x,sr=sf.read(io.BytesIO(r.content)); assert sr==16000 and len(x)>6400
    print(json.dumps({'checks':'health, page, invalid audio, silence, process, waveform, both audio downloads','passed':True,'processing_seconds':d['seconds']},indent=2))

if __name__=='__main__': main()

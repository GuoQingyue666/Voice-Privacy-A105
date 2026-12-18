"""Local/cloud demo. Bind locally by default; see DEPLOY.md before public exposure."""
import io
import json
from typing import Literal
import os
import time
import uuid
import threading
from functools import lru_cache
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from core import tile
from pipeline import model, audio, embed

ROOT=Path(__file__).resolve().parent
FILES=ROOT/'runs/uploads'; FILES.mkdir(parents=True,exist_ok=True)
CHECKPOINT=Path(os.environ.get('UAP_CHECKPOINT',str(ROOT/'runs/selected/patch.pt')))
DEVICE=os.environ.get('UAP_DEVICE','cpu')
torch.set_num_threads(4)
lock=threading.Lock()
app=FastAPI(title='A105 Voice Privacy Lab')

@lru_cache(maxsize=1)
def resources():
    if not CHECKPOINT.is_file(): raise RuntimeError('尚未配置已训练扰动。')
    ck=torch.load(CHECKPOINT,map_location=DEVICE,weights_only=True)
    return model(DEVICE),ck['patch']

@app.get('/')
def index(): return FileResponse(ROOT/'web/index.html')

@app.get('/lab.js')
def script(): return FileResponse(ROOT/'web/lab.js',media_type='text/javascript')

@app.get('/health')
def health():
    return {'service':'ok','checkpoint_available':CHECKPOINT.is_file(),'device':DEVICE,'version':'A105-v2'}

@app.get('/api/study')
def study():
    def read(name):
        return json.loads((ROOT/'runs'/name).read_text(encoding='utf-8'))
    base,aug,extra=read('summary.json'),read('improvement.json'),read('extension.json')
    def rate(r): return r['fooling_rate_on_clean_correct']
    return dict(main=[rate(r) for r in base['rows']]+[rate(aug['original'])],
                quality=read('quality.json')['rows'],
                telephone=[rate(base['robustness'][0]),rate(aug['resampled'])],
                extra=extra)

@app.get('/api/results')
def results():
    import json
    p=ROOT/'runs/summary.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'status':'实验进行中','rows':[]}

@app.get('/api/sample')
def sample():
    p=ROOT/'demo/sample.wav'
    if not p.is_file(): raise HTTPException(404,'示例尚未准备完成')
    return FileResponse(p,media_type='audio/wav',filename='sample.wav')

@app.get('/audio/{name}')
def get_audio(name: str):
    if len(name)!=42 or not name.endswith(('-clean.wav','-saved.wav')):
        raise HTTPException(404)
    try: uuid.UUID(hex=name[:32])
    except ValueError: raise HTTPException(404)
    p=FILES/name
    if not p.is_file(): raise HTTPException(404)
    return FileResponse(p,media_type='audio/wav',filename=name)

def process(data, method='default', channel='original'):
    if not lock.acquire(blocking=False): raise HTTPException(429,'正在处理上一段音频，请稍后再试。')
    source=None
    try:
        now=time.time()
        for p in FILES.glob('*.wav'):
            if now-p.stat().st_mtime>3600: p.unlink(missing_ok=True)
        try:
            with sf.SoundFile(io.BytesIO(data)) as f:
                if f.format not in ('WAV','WAVEX','FLAC') or not 8000<=f.samplerate<=192000:
                    raise HTTPException(400,'请上传采样率为 8–192 kHz 的 WAV 或 FLAC。')
                if not 0.4<=len(f)/f.samplerate<=30 or f.channels>2:
                    raise HTTPException(400,'请选择0.4至30秒的单声道或双声道音频。')
                raw=f.read(dtype='float32',always_2d=True); sr=f.samplerate
        except HTTPException: raise
        except Exception: raise HTTPException(400,'无法读取音频，请使用WAV或FLAC文件。')
        token=uuid.uuid4().hex; source=FILES/f'{token}-input.wav'
        sf.write(source,raw,sr,subtype='FLOAT')
        try: x=audio(source,DEVICE)
        except ValueError: raise HTTPException(400,'音频必须非静音，且采样值有效。')
        m,patch=resources(); start=time.perf_counter()
        if method=='augmented':
            patch=torch.load(ROOT/'runs/resample-aug/patch-epoch-4.pt',map_location=DEVICE,weights_only=True)['patch']
        predictions=None
        with torch.no_grad():
            y=(x+tile(patch,len(x))).clamp(-1,1)
            if channel=='telephone':
                from scipy.signal import resample_poly
                def roundtrip(v):
                    z=resample_poly(resample_poly(v.cpu().numpy(),1,2),2,1)
                    return torch.tensor(z[:len(v)],device=DEVICE)
                x,y=roundtrip(x),roundtrip(y)
            a,b=[F.normalize(embed(m,v[None,:]),dim=-1) for v in (x,y)]
            similarity=F.cosine_similarity(a,b).item()
            if data==(ROOT/'demo/sample.wav').read_bytes():
                with np.load(ROOT/'demo/gallery.npz') as gallery:
                    scores=torch.cat([a,b]).cpu().numpy() @ gallery['vectors'].T
                    predictions=[str(gallery['labels'][i]) for i in scores.argmax(axis=1)]
        if DEVICE.startswith('cuda'): torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        snr=10*torch.log10(x.square().sum()/(y-x).square().sum().clamp_min(1e-12))
        xn=x.cpu().numpy(); yn=y.cpu().numpy()
        sf.write(FILES/f'{token}-clean.wav',xn,16000,subtype='PCM_16')
        sf.write(FILES/f'{token}-saved.wav',yn,16000,subtype='PCM_16')
        envelope=lambda a:[float(np.max(np.abs(c))) for c in np.array_split(a,240)]
        return {'predictions':predictions,'original':f'/audio/{token}-clean.wav','protected':f'/audio/{token}-saved.wav',
            'snr_db':snr.item(),'cosine_similarity':similarity,'seconds':elapsed,'duration':len(x)/16000,
            'waves':[envelope(xn),envelope(yn)],'note':'相似度变化不等于身份识别失败；保护效果请参考独立测试集实验。'}
    finally:
        if source: source.unlink(missing_ok=True)
        lock.release()

@app.post('/api/protect')
async def protect(file: UploadFile, method: Literal['default','augmented']='default',
                  channel: Literal['original','telephone']='original'):
    data=await file.read(10*1024*1024+1)
    await file.close()
    if len(data)>10*1024*1024: raise HTTPException(413,'文件最大10MB。')
    try: return await run_in_threadpool(process,data,method,channel)
    except HTTPException: raise
    except Exception as e:
        import logging
        logging.exception('Audio processing failed')
        raise HTTPException(500,'处理失败，请检查服务日志和模型配置。') from e

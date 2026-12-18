"""Select checkpoints on validation only; evaluate once on held-out test speakers."""
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf
from scipy.signal import resample_poly
from pipeline import model,audio,manifest,embed
from core import tile

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(4); torch.manual_seed(42)
device='cuda' if torch.cuda.is_available() else 'cpu'
m=model(device)

def prepare(csv_path):
    records=manifest(csv_path); gallery={}; tests=[]
    with torch.no_grad():
        for r in records:
            if r['split']=='train': continue
            x=audio(r['path'],device)
            if r['split']=='enroll': gallery.setdefault(r['speaker'],[]).append(embed(m,x[None,:])[0])
            else: tests.append((r,x))
        labels=sorted(gallery)
        vectors=F.normalize(torch.stack([torch.stack(gallery[k]).mean(0) for k in labels]),dim=-1)
    return labels,vectors,tests

def evaluate(prepared,patch,mode='patch',transform=None):
    labels,vectors,tests=prepared; records=[]; rng=torch.Generator(device=device).manual_seed(42)
    def predict(x):
        scores=F.normalize(embed(m,x[None,:]),dim=-1)@vectors.T
        return labels[int(scores.argmax())]
    with torch.no_grad():
        for r,x in tests:
            delta=tile(patch,len(x))
            if mode=='noise':
                delta=torch.randn(x.shape,device=device,generator=rng)*delta.square().mean().sqrt()
            y=(x+delta).clamp(-1,1)
            if transform:
                x=transform(x); y=transform(y)
            p0,p1=predict(x),predict(y)
            snr=(10*torch.log10(x.square().sum()/(y-x).square().sum().clamp_min(1e-12))).item()
            records.append({'path':str(Path(r['path']).relative_to(ROOT)),'speaker':r['speaker'],'duration':len(x)/16000,
                'clean_prediction':p0,'protected_prediction':p1,'snr_db':snr})
    good=[r for r in records if r['speaker']==r['clean_prediction']]
    return {'n':len(records),'clean_accuracy':len(good)/len(records),
        'protected_accuracy':sum(r['speaker']==r['protected_prediction'] for r in records)/len(records),
        'fooling_rate_on_clean_correct':sum(r['speaker']!=r['protected_prediction'] for r in good)/len(good) if good else None,
        'mean_snr_db':float(np.mean([r['snr_db'] for r in records])),'records':records}


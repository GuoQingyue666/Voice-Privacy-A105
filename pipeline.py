"""Small-batch training and honest closed-set evaluation. Run --help first."""
import argparse
import csv
import json
import random
import time
import hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from core import tile, objective


def manifest(path):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or not {'path', 'speaker', 'split'} <= rows[0].keys():
        raise ValueError('CSV requires path,speaker,split; splits: train,enroll,test')
    for r in rows:
        r['path'] = str((path.parent / r['path']).resolve())
        if not Path(r['path']).is_file() or r['split'] not in {'train','enroll','test'}:
            raise ValueError(f'Invalid record: {r}')
    groups = {s: {r['speaker'] for r in rows if r['split']==s} for s in ['train','enroll','test']}
    if groups['train'] & (groups['enroll'] | groups['test']):
        raise ValueError('Training speakers must be disjoint from evaluation speakers')
    if groups['test'] - groups['enroll']:
        raise ValueError('Every test speaker needs an enrollment recording')
    if len({r['path'] for r in rows}) != len(rows):
        raise ValueError('Duplicate audio paths across manifest')
    return rows


def audio(path, device):
    from scipy.signal import resample_poly
    from math import gcd
    import pyloudnorm as pyln
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        g = gcd(sr,16000)
        x = resample_poly(x,16000//g,sr//g)
    if len(x)<6400 or not np.isfinite(x).all() or np.max(np.abs(x))<1e-6:
        raise ValueError(f'Audio must be finite, non-silent, >=0.4s: {path}')
    # -23 LUFS is an explicit reproduction choice; paper does not specify target.
    loudness = pyln.Meter(16000).integrated_loudness(x)
    x = pyln.normalize.loudness(x,loudness,-23.)
    x = x / max(1., float(np.max(np.abs(x)))/.98)
    return torch.tensor(x,dtype=torch.float32,device=device)


def model(device):
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    cached=Path(__file__).resolve().parent/'cache/ecapa'
    if (cached/'embedding_model.ckpt').is_file():
        # SpeechBrain 1.0.3 COPY mode raises FileNotFoundError for this optional file.
        if not (cached/'custom.py').exists():
            (cached/'custom.py').write_text('# No custom classes required for ECAPA.\n',encoding='utf-8')
        m=EncoderClassifier.from_hparams(source=str(cached), savedir=str(cached.parent/'runtime'),
            overrides={'pretrained_path':cached.as_posix()},local_strategy=LocalStrategy.COPY,
            run_opts={'device':device})
    else:
        m = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb',
            savedir=str(cached),local_strategy=LocalStrategy.COPY,run_opts={'device':device})
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m


def embed(m, x):
    return m.encode_batch(x).reshape(x.shape[0],-1)


def main():
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','train','evaluate','protect'])
    p.add_argument('--manifest'); p.add_argument('--input')
    p.add_argument('--output',default='runs/default')
    p.add_argument('--checkpoint'); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs',type=int,default=3); p.add_argument('--seconds',type=float,default=5)
    p.add_argument('--loss',choices=['exp_tv','l2'],default='exp_tv'); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--baseline',choices=['patch','noise'],default='patch',help='Noise matches tiled patch RMS before output clipping')
    p.add_argument('--augment',choices=['none','resample'],default='none')
    a=p.parse_args()
    if a.epochs<1 or a.seconds<=0: p.error('epochs and seconds must be positive')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if a.action=='protect':
        ck=torch.load(a.checkpoint,map_location=a.device,weights_only=True)
        x=audio(a.input,a.device); y=(x+tile(ck['patch'],len(x))).clamp(-1,1)
        sf.write(out/'protected.wav',y.cpu().numpy(),16000,subtype='PCM_16'); return
    rows=manifest(a.manifest)
    if a.action=='check':
        for r in rows: audio(r['path'],'cpu')
        print(json.dumps({'valid_audio_files':len(rows),'device':a.device})); return
    m=model(a.device)
    if a.action=='train':
        train=[r for r in rows if r['split']=='train']
        if not train: raise ValueError('No training samples')
        # Zero initialization makes cosine similarity stationary at identical inputs.
        patch=torch.nn.Parameter(torch.empty(3200,device=a.device).uniform_(-.001,.001))
        opt=torch.optim.Adam([patch],lr=.003)
        history=[]; started=time.time()
        for epoch in range(a.epochs):
            random.shuffle(train); losses=[]
            for r in train:
                x=audio(r['path'],a.device); n=int(16000*a.seconds)
                x=tile(x,n)[None,:]
                protected=(x+tile(patch,n)).clamp(-1,1)
                if a.augment=='resample' and random.random()<.5:
                    from torchaudio.functional import resample
                    x=resample(resample(x,16000,8000),8000,16000)
                    protected=resample(resample(protected,16000,8000),8000,16000)
                with torch.no_grad(): clean=embed(m,x)
                opt.zero_grad(); pred=embed(m,protected)
                loss=objective(clean,pred,patch,a.loss)
                if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
                loss.backward()
                if patch.grad is None or not torch.isfinite(patch.grad).all(): raise RuntimeError('Invalid input gradient')
                opt.step()
                with torch.no_grad(): patch.clamp_(-.01,.01)
                losses.append(loss.item())
            result={'epoch':epoch+1,'loss':sum(losses)/len(losses),'elapsed_seconds':time.time()-started,
                    'peak_memory_mb':torch.cuda.max_memory_allocated()/1024**2 if a.device.startswith('cuda') else None}
            history.append(result); print(result,flush=True)
            torch.save({'patch':patch.detach().cpu(),'config':vars(a)},out/'patch.pt')
            torch.save({'patch':patch.detach().cpu(),'config':vars(a)},out/f'patch-epoch-{epoch+1}.pt')
            (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        return
    ck=torch.load(a.checkpoint,map_location=a.device,weights_only=True); patch=ck['patch']
    gallery={}
    with torch.no_grad():
        for r in rows:
            if r['split']=='enroll': gallery.setdefault(r['speaker'],[]).append(embed(m,audio(r['path'],a.device)[None,:])[0])
        labels=sorted(gallery)
        if len(labels)<2: raise ValueError('Need at least two evaluation speakers')
        vectors=F.normalize(torch.stack([torch.stack(gallery[k]).mean(0) for k in labels]),dim=-1)
        results=[]
        for r in rows:
            if r['split']!='test': continue
            x=audio(r['path'],a.device); delta=tile(patch,len(x))
            if a.baseline=='noise':
                noise=torch.randn_like(x)
                delta=noise * (delta.square().mean().sqrt()/noise.square().mean().sqrt().clamp_min(1e-12))
            y=(x+delta).clamp(-1,1)
            pred=[]
            for v in [x,y]: pred.append(labels[int((F.normalize(embed(m,v[None,:]),dim=-1)@vectors.T).argmax())])
            snr=10*torch.log10(x.square().sum()/(y-x).square().sum().clamp_min(1e-12))
            results.append({'speaker':r['speaker'],'clean_prediction':pred[0],'protected_prediction':pred[1],'snr_db':snr.item()})
    if not results: raise ValueError('No test samples')
    correct=[r for r in results if r['speaker']==r['clean_prediction']]
    summary={'baseline':a.baseline,'seed':a.seed,'checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
      'manifest_sha256':hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
      'n':len(results),'clean_accuracy':len(correct)/len(results),
      'protected_accuracy':sum(r['speaker']==r['protected_prediction'] for r in results)/len(results),
      'fooling_rate_on_clean_correct':sum(r['speaker']!=r['protected_prediction'] for r in correct)/len(correct) if correct else None,
      'results':results}
    (out/'evaluation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(summary)


if __name__=='__main__': main()

"""STOI and corpus WER on all 40 held-out recordings, using Whisper tiny.en."""
import json,re
from pathlib import Path
import numpy as np
import torch
import whisper
from pystoi import stoi
from pipeline import audio,manifest
from core import tile

ROOT=Path(__file__).resolve().parent; torch.set_num_threads(4)
summary=json.loads((ROOT/'runs/summary.json').read_text(encoding='utf-8'))
improved=json.loads((ROOT/'runs/improvement.json').read_text(encoding='utf-8'))
paths={'exp-tv':summary['selected']['exp-tv'],'l2':summary['selected']['l2'],'resample-aug':improved['selected_checkpoint']}
patches={k:torch.load(ROOT/Path(v.replace('\\','/')),map_location='cpu',weights_only=True)['patch'] for k,v in paths.items()}
transcripts={}
for p in (ROOT/'data/LibriSpeech/dev-clean').rglob('*.trans.txt'):
    for line in p.read_text(encoding='utf-8').splitlines():
        key,text=line.split(' ',1); transcripts[key]=text
asr=whisper.load_model(str(ROOT/'cache/whisper/tiny.en.pt'),device='cuda' if torch.cuda.is_available() else 'cpu')
def words(s): return re.findall(r"[A-Z]+(?:'[A-Z]+)?",s.upper())
def edits(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1): row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]
records=[]
for r in manifest(ROOT/'manifest-test.csv'):
    if r['split']!='test': continue
    x=audio(r['path'],'cpu'); reference=transcripts[Path(r['path']).stem]
    variants={'clean':x,**{k:(x+tile(p,len(x))).clamp(-1,1) for k,p in patches.items()}}
    for name,y in variants.items():
        result=asr.transcribe(y.numpy(),language='en',temperature=0,fp16=torch.cuda.is_available(),condition_on_previous_text=False)
        item={'file':Path(r['path']).name,'method':name,'reference':reference,'transcript':result['text'],
          'edits':edits(words(reference),words(result['text'])),'reference_words':len(words(reference)),
          'stoi':1. if name=='clean' else float(stoi(x.numpy(),y.numpy(),16000,extended=False))}
        records.append(item)
    print('quality clips',len(records)//4,flush=True)
    (ROOT/'runs/quality-progress.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
rows=[]
for name in variants:
    rs=[r for r in records if r['method']==name]
    rows.append({'method':name,'n':len(rs),'wer':sum(r['edits'] for r in rs)/sum(r['reference_words'] for r in rs),
        'mean_stoi':float(np.mean([r['stoi'] for r in rs]))})
(ROOT/'runs/quality.json').write_text(json.dumps({'asr':'Whisper tiny.en; English; greedy temperature 0; not paper ASR configuration','rows':rows,'records':records},ensure_ascii=False,indent=2),encoding='utf-8')
print(rows,flush=True)

"""Evaluate resampling augmentation on the existing fixed partition."""
import json
from pathlib import Path
import torch
from evaluation import *
validation=prepare(ROOT/'manifest-validation.csv')
candidates=[]
for p in sorted((ROOT/'runs/resample-aug').glob('patch-epoch-*.pt')):
    patch=torch.load(p,map_location=device,weights_only=True)['patch']
    def telephone(x):
        a=x.cpu().numpy(); a=resample_poly(resample_poly(a,1,2),2,1)[:len(a)]
        return torch.tensor(a,device=device)
    clean=evaluate(validation,patch); tel=evaluate(validation,patch,transform=telephone)
    score=((clean['fooling_rate_on_clean_correct'] or 0)+(tel['fooling_rate_on_clean_correct'] or 0))/2
    candidates.append((score,p,clean,tel)); print('validation augmentation',p.name,score,flush=True)
best=max(candidates,key=lambda t:(t[0],t[2]['mean_snr_db']))
patch=torch.load(best[1],map_location=device,weights_only=True)['patch']; test=prepare(ROOT/'manifest-test.csv')
result={'selected_checkpoint':str(best[1].relative_to(ROOT)),
        'selection':'验证集原始/8kHz条件识别失败率均值最大，平分时原始条件SNR最高。',
        'validation':[{'checkpoint':p.name,'score':s} for s,p,_,_ in candidates],
        'original':evaluate(test,patch),'resampled':evaluate(test,patch,transform=telephone)}
(ROOT/'runs/improvement.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('test augmentation',result['original']['fooling_rate_on_clean_correct'],result['resampled']['fooling_rate_on_clean_correct'],flush=True)

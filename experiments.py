from evaluation import *

validation=prepare(ROOT/'manifest-validation.csv'); selected={}; validation_rows=[]
for method in ['exp-tv','l2']:
    candidates=[]
    for path in sorted((ROOT/'runs'/method).glob('patch-epoch-*.pt')):
        patch=torch.load(path,map_location=device,weights_only=True)['patch']
        result=evaluate(validation,patch)
        result.update(method=method,checkpoint=str(path.relative_to(ROOT))); validation_rows.append(result)
        candidates.append((result,path))
        print('validation',method,path.name,result['fooling_rate_on_clean_correct'],flush=True)
    if not candidates: raise RuntimeError(f'No checkpoints for {method}')
    selected[method]=max(candidates,key=lambda t:((t[0]['fooling_rate_on_clean_correct'] or 0),t[0]['mean_snr_db']))[1]
(ROOT/'runs/validation.json').write_text(json.dumps(validation_rows,indent=2),encoding='utf-8')
del validation
test=prepare(ROOT/'manifest-test.csv'); rows=[]
for method in ['exp-tv','l2','noise']:
    path=selected['exp-tv' if method=='noise' else method]
    patch=torch.load(path,map_location=device,weights_only=True)['patch']
    result=evaluate(test,patch,mode='noise' if method=='noise' else 'patch')
    result.update(method={'exp-tv':'Exponential TV','l2':'L2 对照','noise':'匹配强度随机噪声'}[method],checkpoint=str(path.relative_to(ROOT)),
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    rows.append(result); print('test',method,result['fooling_rate_on_clean_correct'],flush=True)

path=selected['exp-tv']; patch=torch.load(path,map_location=device,weights_only=True)['patch']
def telephone(x):
    a=x.cpu().numpy(); a=resample_poly(resample_poly(a,1,2),2,1)[:len(a)]
    return torch.tensor(a,device=device)
robust=[]
for name,fn in [('8kHz往返重采样',telephone),('8位量化',lambda x:(x*127).round()/127)]:
    r=evaluate(test,patch,transform=fn); r['condition']=name; robust.append(r)
summary={'description':'LibriSpeech dev-clean重新划分的课程实验：24位训练说话人、8位验证说话人、8位测试说话人；测试40段，注册24段。不是原论文VoxCeleb2完整复现。',
  'selection_rule':'在验证集5个轮次中按识别失败率最大、相同则SNR最高选模；测试集不参与选模。',
  'seed':42,'training_clips':240,'epochs':5,'training_seconds':20,'batch_size':1,
  'rows':rows,'robustness':robust,'selected':{k:str(v.relative_to(ROOT)) for k,v in selected.items()}}
(ROOT/'runs/summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'runs/selected').mkdir(exist_ok=True); shutil.copy2(path,ROOT/'runs/selected/patch.pt')
(ROOT/'demo').mkdir(exist_ok=True)
r,x=test[2][0]  # fixed first test record, not selected by protection success
sf.write(ROOT/'demo/sample.wav',x.cpu().numpy(),16000,subtype='PCM_16')
sf.write(ROOT/'demo/protected.wav',(x+tile(patch,len(x))).clamp(-1,1).cpu().numpy(),16000,subtype='PCM_16')
(ROOT/'demo/source.json').write_text(json.dumps(dict(r,path=Path(r['path']).relative_to(ROOT).as_posix()),indent=2),encoding='utf-8')
print('Saved summary and selected checkpoint',flush=True)

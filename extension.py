"""Fixed-checkpoint follow-up on unused recordings from the same test speakers."""
from evaluation import ROOT, prepare, evaluate, device, torch, json, np, resample_poly
import csv, random
from pathlib import Path

def channel(x):
    a = resample_poly(resample_poly(x.cpu().numpy(),1,2),2,1)[:len(x)]
    return torch.tensor(a,device=device)

def main():
    with (ROOT/'manifest-test.csv').open(encoding='utf-8-sig') as f:
        old=list(csv.DictReader(f))
    used={r['path'] for r in old}
    rows=[r for r in old if r['split']=='enroll']
    speakers=sorted({r['speaker'] for r in rows})
    for person in speakers:
        pool=sorted(p.relative_to(ROOT).as_posix() for p in (ROOT/'data/LibriSpeech/dev-clean'/person).rglob('*.flac'))
        pool=[p for p in pool if p not in used]
        for p in random.Random(1218+int(person)).sample(pool,15):
            rows.append(dict(path=p,speaker=person,split='test'))
    dest=ROOT/'manifest-extra.csv'
    with dest.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','speaker','split'])
        writer.writeheader()
        writer.writerows(rows)
    batch=prepare(dest)
    improved=json.loads((ROOT/'runs/improvement.json').read_text(encoding='utf-8'))
    results={}
    for name,path in [('default','runs/selected/patch.pt'),('augmented',improved['selected_checkpoint'].replace('\\','/'))]:
        patch=torch.load(ROOT/path,map_location=device,weights_only=True)['patch']
        p=patch.cpu().numpy().astype(float)
        power=abs(np.fft.fft(p))**2
        high=float(power[abs(np.fft.fftfreq(len(p),1/16000))>=4000].sum()/power.sum())
        a=patch.repeat(50)
        retained=float(channel(a).square().sum()/a.square().sum())
        results[name]=dict(high_band=high,energy_retained=retained)
        for condition,fn in [('original',None),('telephone',channel)]:
            r=evaluate(batch,patch,transform=fn)
            results[name][condition]=r
            print(name,condition,high,retained,r['clean_accuracy'],r['fooling_rate_on_clean_correct'],flush=True)
    (ROOT/'runs/extension.json').write_text(json.dumps(results,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()

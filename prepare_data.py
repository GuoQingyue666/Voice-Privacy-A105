"""Deterministic course-scale split of downloaded LibriSpeech dev-clean.
This is a new experimental partition, not the original LibriSpeech benchmark.
"""
import csv
import json
import random
from pathlib import Path

root=Path(__file__).resolve().parent
source=root/'data/LibriSpeech/dev-clean'
speakers=sorted(p for p in source.iterdir() if p.is_dir())
random.Random(42).shuffle(speakers)
assert len(speakers)>=40, 'Expected full dev-clean set'
groups={'train':speakers[:24],'validation':speakers[24:32],'test':speakers[32:40]}
train=[]; evaluations={}
for group, people in groups.items():
    records=[]
    for person in people:
        files=sorted(person.rglob('*.flac'))
        random.Random(42+int(person.name)).shuffle(files)
        count=10 if group=='train' else 8
        for i,f in enumerate(files[:count]):
            split='train' if group=='train' else ('enroll' if i<3 else 'test')
            records.append({'path':f.relative_to(root).as_posix(),'speaker':person.name,'split':split})
    if group=='train': train=records
    else: evaluations[group]=records
for group in ['validation','test']:
    with (root/f'manifest-{group}.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','speaker','split']); writer.writeheader()
        writer.writerows(train+evaluations[group])
(root/'data/split.json').write_text(json.dumps({k:[p.name for p in v] for k,v in groups.items()},indent=2),encoding='utf-8')
print('240 training clips / 24 speakers; validation and test each 8 unseen speakers, 24 enrollment + 40 test clips.')

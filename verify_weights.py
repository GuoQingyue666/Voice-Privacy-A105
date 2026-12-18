import json, hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
files=json.loads((root/'weights.json').read_text('utf8'))
bad=[name for name,h in files.items() if not (root/name).is_file() or hashlib.sha256((root/name).read_bytes()).hexdigest()!=h]
if bad: raise SystemExit('Missing or damaged files: '+', '.join(bad))
print('Verified',len(files),'files')

"""Offline diagnostic; no package installation or network requests."""
import importlib.util
import json
import shutil
import subprocess
import sys

info={'python':sys.version,'executable':sys.executable,
      'packages':{k:importlib.util.find_spec(k) is not None for k in ['torch','torchaudio','speechbrain','numpy','soundfile','pyloudnorm','scipy']}}
if shutil.which('nvidia-smi'):
    r=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],capture_output=True,text=True)
    info['gpu']=r.stdout.strip() or r.stderr.strip()
if info['packages']['torch']:
    try:
        import torch
        info['torch_version']=torch.__version__; info['cuda_available']=torch.cuda.is_available()
        if torch.cuda.is_available():
            x=torch.ones(8,device='cuda'); info['cuda_tensor_check']=x.sum().item()==8
    except Exception as e: info['torch_error']=str(e)
print(json.dumps(info,ensure_ascii=False,indent=2))

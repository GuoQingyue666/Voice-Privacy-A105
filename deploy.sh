#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v docker >/dev/null || { echo 'Install Docker first'; exit 1; }
docker build -t voice-privacy:a105-v2 .
docker run -d --name a105-v2 --restart unless-stopped -p 127.0.0.1:8000:8000 voice-privacy:a105-v2
for n in {1..60}; do
  if curl -fsS http://127.0.0.1:8000/health 2>/dev/null | grep -q A105-v2; then
    docker exec -i a105-v2 python - <<'PY'
import requests, pathlib, datetime
base='http://127.0.0.1:8000'
print(datetime.datetime.now(datetime.timezone.utc))
print(requests.get(base+'/health',timeout=10).json())
assert requests.get(base+'/api/study',timeout=10).json()['extra']['default']['original']['n']==120
for mode,channel in [('default','original'),('default','telephone'),('augmented','telephone')]:
    r=requests.post(base+'/api/protect',params=dict(method=mode,channel=channel),
        files={'file':('sample.wav',pathlib.Path('demo/sample.wav').read_bytes())},timeout=120)
    r.raise_for_status()
    d=r.json()
    assert len(d['predictions'])==2
    assert requests.get(base+d['protected'],timeout=20).content[:4]==b'RIFF'
    print(mode,channel,d['predictions'],round(d['seconds'],3),'s')
PY
    exit 0
  fi
  sleep 2
done
docker logs --tail 30 a105-v2
exit 1

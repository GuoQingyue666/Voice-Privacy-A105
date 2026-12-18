"""Start the local demo and open the browser only after it is ready."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
URL = 'http://127.0.0.1:8000'
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ready():
    try:
        with opener.open(URL + '/health', timeout=1) as response:
            status = json.load(response)
        return status.get('service') == 'ok' and status.get('checkpoint_available') is True
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    if not ready():
        logs = ROOT/'runs'
        logs.mkdir(exist_ok=True)
        with (logs/'server.log').open('ab') as log:
            process = subprocess.Popen(
                [sys.executable, '-m', 'uvicorn', 'server:app', '--host', '127.0.0.1', '--port', '8000'],
                cwd=ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                start_new_session=os.name != 'nt')
        (logs/'server.pid').write_text(str(process.pid), encoding='ascii')
        for _ in range(90):
            if ready():
                break
            if process.poll() is not None:
                raise RuntimeError('Server could not start. See runs/server.log.')
            time.sleep(1)
        else:
            process.terminate()
            raise RuntimeError('Startup timed out. See runs/server.log.')
    print('Ready: ' + URL)
    print('The service runs in the background. Closing this window will not stop it.')
    if not args.no_browser:
        webbrowser.open(URL)


if __name__ == '__main__':
    main()

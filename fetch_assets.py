"""Fetch official evaluation assets with resume, progress and checksum validation.
The release already includes ECAPA weights and trained patches.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent
WHISPER_HASH = 'd3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03'


def digest(path, algorithm):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def download(url, target, algorithm, expected, proxy=None, direct=False):
    if target.exists() and digest(target, algorithm) == expected:
        print('Verified:', target.name, flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.partial')
    curl = shutil.which('curl.exe') or shutil.which('curl')
    if not curl:
        raise RuntimeError('curl is required for resumable downloads')
    command = [curl, '-fL', '--retry', '3', '--connect-timeout', '20',
               '--max-time', '1800', '--speed-time', '60', '--speed-limit', '1024',
               '-C', '-', '-o', str(partial)]
    if direct:
        command += ['--noproxy', '*']
    elif proxy:
        command += ['--proxy', proxy]
    print('Downloading:', target.name, flush=True)
    subprocess.run(command + [url], check=True)
    if digest(partial, algorithm) != expected:
        raise RuntimeError(f'Checksum mismatch: {partial}; remove the partial file and retry')
    partial.replace(target)
    print('Checksum passed:', target.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', action='store_true')
    parser.add_argument('--whisper', action='store_true')
    parser.add_argument('--proxy', default=os.environ.get('HTTPS_PROXY'))
    args = parser.parse_args()
    if not args.data and not args.whisper:
        parser.error('Choose --data and/or --whisper')
    proxy = args.proxy
    if not proxy and os.name == 'nt':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                    r'Software\Microsoft\Windows\CurrentVersion\Internet Settings') as key:
                enabled = winreg.QueryValueEx(key, 'ProxyEnable')[0]
                value = winreg.QueryValueEx(key, 'ProxyServer')[0]
                if enabled and value.startswith(('127.0.0.1:', 'localhost:')):
                    proxy = 'http://' + value
        except OSError:
            pass
    if args.data:
        archive = ROOT/'data/dev-clean.tar.gz'
        download('https://openslr.elda.org/resources/12/dev-clean.tar.gz', archive,
                 'md5', '42e2234ba48799c1f50f24a7926300a1', proxy)
        with tarfile.open(archive, 'r:gz') as package:
            package.extractall(ROOT/'data', filter='data')
        print('Extracted dev-clean. Next run prepare_data.py', flush=True)
    if args.whisper:
        # This host worked directly on the development machine; proxy TLS failed.
        download(f'https://openaipublic.azureedge.net/main/whisper/models/{WHISPER_HASH}/tiny.en.pt',
                 ROOT/'cache/whisper/tiny.en.pt', 'sha256', WHISPER_HASH, direct=True)


if __name__ == '__main__':
    main()

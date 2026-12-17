#!/bin/bash
# Called unprivileged in a new private staging directory, with an empty runtime destination.
set -euo pipefail
umask 077
stage=$1
runtime=$2
[[ $EUID != 0 && -O $stage && -O $runtime && ! -L $runtime ]]
cd -- "$stage"
base=https://github.com/astral-sh/python-build-standalone/releases/download/20260929
python_url=$base/cpython-3.10.21%2B20260929-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
uv_url=https://files.pythonhosted.org/packages/b9/93/0e053a2ca4523ee9825ccbedeb7121470d0a188933f11688b6d90d7f5c08/uv-0.13.7-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
python3 -ISB - "$python_url" "$uv_url" <<'PY'
import sys
from shutil import copyfileobj
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

class HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != 'https':
            raise ValueError('Refusing non-HTTPS runtime redirect')
        return super().redirect_request(req, fp, code, msg, headers, newurl)

fetch = build_opener(HTTPSRedirect())
for url, name in zip(sys.argv[1:], ('cpython.tar.gz', 'uv.whl')):
    with fetch.open(url, timeout=60) as src, open(name, 'xb') as dst:
        copyfileobj(src, dst, 1 << 20)
PY
sha256sum --check - <<'SUMS'
e2898f530fe045bf3d794e55802a6f86d80fc46d8e9451a3beb6200dd90be161  cpython.tar.gz
2c9bdc4a872b60a93c5f26c0791089ea11585a4f9d3b3c017d78eb8487505e25  uv.whl
SUMS
tar --extract --gzip --file=cpython.tar.gz --directory="$runtime" --strip-components=1 --no-same-owner --no-same-permissions
python3 -ISB - <<'PY'
from shutil import copyfileobj
from zipfile import ZipFile
with ZipFile('uv.whl') as wheel, wheel.open('uv-0.13.7.data/scripts/uv') as src, open('uv', 'xb') as dst:
    copyfileobj(src, dst)
PY
chmod 0700 uv
rm -f -- cpython.tar.gz uv.whl

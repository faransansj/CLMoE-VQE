#!/usr/bin/env bash
# All downloads, Python imports and dataset verification run as the administrator's normal UID.
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin LC_ALL=C
umask 077
stage=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
bind=/run/scot-native-storage
[[ $(hostname -s) == user-G5500-V7 && $(id -un) == user && $EUID != 0 && -t 0 ]]
[[ $stage =~ ^/run/scot-native-storage/scot-service-install-[a-zA-Z0-9_]{8}$ && -O $stage && $(stat -c %a "$stage") == 700 ]]
[[ $(findmnt -rn -o TARGET,FSTYPE -T "$stage") == "$bind ext4" ]]
guard=(/usr/bin/python3 -ISB "$stage/restricted/control.py")
"${guard[@]}" check-storage
[[ $(getent passwd scot-runner | cut -d: -f7) == /usr/local/sbin/scot-runner-gate ]]
exec 9>"$stage/install.lock"
flock -n 9
bundle=$bind/scot-native-service
identity=$(cd "$stage" && sha256sum restricted/* tools/* reference.json manifest.json runtime-packages.json *.patch | sha256sum | cut -d' ' -f1)
if [[ -e $bundle || -L $bundle ]]; then
  marker=$bundle/installer.sha256
  [[ $(realpath -e "$bundle") == "$bundle" && -O $bundle && -f $marker && ! -L $marker ]]
  prior=$(cat "$marker")
  if [[ $prior != "$identity" ]]; then
    # Only an exact reviewed old/new pair may reuse a published runtime.
    [[ $prior =~ ^[0-9a-f]{64}$ ]] && grep -Fxq -- "$prior $identity" "$stage/bundle-upgrades.sha256" || {
      echo "STOP: existing deployment differs; no files replaced: $bundle" >&2; exit 1;
    }
    echo 'Reusing verified bundle for control-plane upgrade; no package installation.'
  fi
else
  # Discover by metadata alone; never start the historical venv (not even -V).
  oldsite=$("${guard[@]}" select-base)
  avail=$(df -B1 --output=avail "$stage" | tail -1)
  required=18
  [[ $oldsite != private ]] || required=28  # room for CUDA wheels and their unpacked private copy
  (( avail >= required * 1024**3 )) || { echo "STOP: need $required GiB on /data for staging" >&2; exit 1; }
  build=$(mktemp -d "$bind/scot-native-build-XXXXXXXX")
  echo "BUILD=$build"
  mkdir "$stage"/{home,cache,tmp} "$build"/{runtime,base-packages,tools}
  mkdir -p "$build/env/bin" "$build/env/lib/python3.10/site-packages"
  export HOME="$stage/home" TMPDIR="$stage/tmp" XDG_CACHE_HOME="$stage/cache"
  export UV_CACHE_DIR="$stage/cache/uv" UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
  export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
  unset PYTHONPATH PYTHONHOME VIRTUAL_ENV LD_LIBRARY_PATH LD_PRELOAD
  runtime=$build/runtime
  uv=$stage/uv
  bash "$stage/restricted/install-runtime.sh" "$stage" "$runtime"
  # Construct a clean overlay without uv probing or executing the old venv or
  # processing any old .pth through its site initialization.
  py=$build/env/bin/python
  ln -s "$runtime/bin/python3.10" "$py"
  ln -s python "$build/env/bin/python3"
  ln -s python "$build/env/bin/python3.10"
  printf 'home = %s/bin\ninclude-system-site-packages = false\nversion = 3.10.21\n' "$runtime" > "$build/env/pyvenv.cfg"
  site=$build/env/lib/python3.10/site-packages
  nextqa=('pandas==1.5.3' 'nltk==3.9.2' 'pytz==2025.2' 'joblib==1.5.2')
  wheels=("$uv" --no-config --no-cache pip install --index-url https://pypi.org/simple --python "$py" --only-binary=:all:)
  if [[ $oldsite == private ]]; then
    # Reconstruct the inventoried Linux CUDA wheel set, not packages from an
    # unauthenticated alias. No source distributions, editable installs or external URLs.
    (cd "$stage"; echo '4c2ec649d58a376621bcd0c2f5d3572d844b116068dff38d8855eadc4f8b653d  runtime-packages.json' | sha256sum -c -)
    /usr/bin/python3 -ISB - "$stage/runtime-packages.json" > "$stage/base-requirements.txt" <<'PY'
import json, sys
for item in json.load(open(sys.argv[1])):
    assert item['direct_url'] is None
    print(f"{item['name']}=={item['version']}")
PY
    oldsite=$build/base-packages
    "${wheels[@]}" --target "$oldsite" --no-deps -r "$stage/base-requirements.txt" "${nextqa[@]}"
    printf '%s\n' "$bundle/base-packages" > "$build/base-packages-path"
  else
    # Read version metadata without adding the inherited directory to sys.path.
    /usr/bin/python3 -ISB - "$oldsite" > "$stage/constraints.txt" <<'PY'
import sys
from importlib.metadata import distributions
wanted = {'numpy', 'click', 'python-dateutil', 'regex', 'six', 'tqdm', 'tzdata'}
for dist in distributions(path=[sys.argv[1]]):
    name = dist.metadata['Name'].lower()
    if name in wanted:
        print(f"{name}=={dist.version}")
PY
    "${wheels[@]}" -c "$stage/constraints.txt" "${nextqa[@]}"
    printf '%s\n' "$oldsite" > "$build/base-packages-path"
  fi
  printf '%s\n' "$oldsite" > "$site/scot-base.pth"
  "$py" -I -B - "$oldsite" <<'PY'
from pathlib import Path
import sys, torch, torchvision, transformers
assert sys.version_info[:3] == (3,10,21), sys.version
assert Path(torch.__file__).resolve().is_relative_to(Path(sys.argv[1]))
assert torch.__version__ == '2.2.2+cu121' and torch.version.cuda == '12.1', torch.__version__
assert torchvision.__version__.split('+')[0] == '0.17.2', torchvision.__version__
assert transformers.__version__ == '4.30.2', transformers.__version__
PY
  cp -f -- "$stage/tools/"*.py "$build/tools/"
  install -m 0755 "$stage/restricted/worker.sh" "$build/worker.sh"
  install -m 0644 "$stage/restricted/probe.py" "$build/tools/probe.py"
  "$py" -I -B "$stage/restricted/prepare.py" "$stage" "$build"
  # Relocate only the new overlay. No inherited runtime or packages are modified.
  ln -sfn ../../runtime/bin/python3.10 "$py"
  printf 'home = /opt/scot/runtime/bin\ninclude-system-site-packages = false\nversion = 3.10.21\n' > "$build/env/pyvenv.cfg"
  printf '/opt/scot/base-packages\n' > "$site/scot-base.pth"
  printf '%s\n' "$identity" > "$build/installer.sha256"
  # The bundle contains published code/data and no secrets. chmod physical new entries only;
  # in particular never chmod through source -> model/dataset links or into the original env.
  find -P "$build" -type d -exec chmod 0755 -- {} +
  find -P "$build" -type f -exec chmod a+rX,go-w -- {} +
  mv -nT -- "$build" "$bundle"
  [[ ! -e $build ]] || { echo 'STOP: another installer published a bundle concurrently'; exit 1; }
fi
echo "NATIVE_BUNDLE_READY: $bundle"

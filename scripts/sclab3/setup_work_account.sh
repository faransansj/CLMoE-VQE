#!/usr/bin/env bash
# Run once from the administrator's local terminal. No sshd/sudoers changes.
set -euo pipefail
key=$HOME/.ssh/sclab3_scot
host=165.132.172.62
[[ $# == 0 && -t 0 && -t 1 ]] || { echo 'Run in your local interactive terminal.' >&2; exit 2; }
[[ $(ssh-keygen -lf "$key.pub" | awk '{print $2}') == SHA256:mA1VIeMpax9OM0EiQIParjFq7cWWOHeJmEJDgGSdzwg ]] || { echo 'Unexpected experiment public key.' >&2; exit 1; }
read -r kind pub _ < "$key.pub"
[[ $kind == ssh-ed25519 && $pub =~ ^[A-Za-z0-9+/=]+$ ]]
opts=(-o StrictHostKeyChecking=yes -o ForwardAgent=no -o ForwardX11=no -o ClearAllForwardings=yes -o ControlPath=none -o ConnectTimeout=15)
setup=$(cat <<'REMOTE'
set -euo pipefail
umask 077
a=scot-work
home=/home/$a
assets=/run/scot-work-assets
bundle=/run/scot-native-storage/scot-native-service
[[ $(hostname -s) == user-G5500-V7 && $(id -un) == user ]]
command -v setfacl >/dev/null
if getent passwd "$a" >/dev/null || getent group "$a" >/dev/null || [[ -e $home || -L $home || -e $assets || -L $assets ]]; then
  echo 'STOP: account, group, home or assets mountpoint already exists. Nothing overwritten.' >&2; exit 1
fi
cd -P /data/midori
[[ $PWD == /data/midori && $(findmnt -nro SOURCE -T .) == /dev/sdb1 && -O . ]]
python3 -ISB -c 'import os,json; s=os.stat("."); r=json.load(open("/var/lib/scot-native-storage/anchor.json")); assert (s.st_dev,s.st_ino)==(r["dev"],r["parent_ino"])'
[[ -s $bundle/ready/readiness.json && -x $bundle/runtime/bin/python3.10 && ! -L $bundle ]]
sudo -v
# Never run root file operations relative to the shared /data tree.
sudo sh -c 'cd / && exec /usr/sbin/useradd -m -U -d /home/scot-work -s /bin/bash scot-work'
[[ $(id -Gn "$a") == "$a" ]]
denial=$(sudo env LC_ALL=C /usr/bin/sudo -n -ll -U "$a" 2>&1) || :
[[ $denial == "User $a is not allowed to run sudo on $(hostname -s)." ]] || { echo 'STOP: no-sudo policy not established. No key installed.' >&2; exit 1; }
# Only this new directory gets an ACL; no chown/chmod of existing experiments.
work=$(mktemp -d scot-work-XXXXXXXX)
cd -P "$work"
[[ -O . && $(stat -c %a .) == 700 && $PWD == /data/midori/scot-work-* ]]
work=$PWD
setfacl -m "u:$a:rwx" .
# Published assets are already readable. Expose ONLY that subtree without copying
# CUDA wheels or changing permissions on the original 0700 staging parent.
(cd / && sudo mkdir -m 0755 "$assets" && sudo mount -o bind,ro,nosuid,nodev "$bundle" "$assets")
case ,$(findmnt -nro VFS-OPTIONS --mountpoint "$assets"), in *,ro,*) ;; *) echo 'STOP: assets not read-only' >&2; exit 1;; esac
sudo -H -u "$a" ln -s -- "$work" "$home/work"
sudo -H -u "$a" ln -s -- "$assets" "$work/assets"
sudo -H -u "$a" sh -ec 'cd "$HOME/work"; test -r assets/ready/readiness.json; test -x assets/runtime/bin/python3.10; d=$(mktemp -d .access-XXXXXX); rmdir "$d"'
# Preserve just our two kernel OOM records if available; no journal group grant.
journalctl -k --no-pager --since '2026-11-25 17:12:00' --until '2026-11-25 17:16:00' -g 'oom-kill:.*scot-nextqa-G[01][.]service' > prior-fold-oom.log || :
chmod 0444 prior-fold-oom.log
# Login enabled last. Only the public key is passed. No forwarding or SSH agent.
sudo -H -u "$a" /bin/bash -ec 'umask 077; cd "$HOME"; mkdir -m 700 .ssh; set -C; printf "restrict,pty ssh-ed25519 %s scot-work\n" "$1" > .ssh/authorized_keys' _ "$1"
printf 'ACCOUNT_CONFIGURED: %s | work=%s\n' "$a" "$work"
REMOTE
)
# Existing administrator login uses Bash. The PTY is for the operator's sudo password.
printf -v cmd 'exec /bin/bash -ec %q _ %q' "$setup" "$pub"
ssh -tt "${opts[@]}" "user@$host" "$cmd"
ssh -T "${opts[@]}" -i "$key" -o IdentitiesOnly=yes -o PreferredAuthentications=publickey "scot-work@$host" 'set -eu; test "$(id -Gn)" = scot-work; cd -P "$HOME/work"; test -r assets/ready/readiness.json; test -w .; id; printf "SCOT_WORK_READY: %s\n" "$PWD"'

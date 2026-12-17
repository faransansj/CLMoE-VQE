# SCLAB3: one VQAv2 rank-16 GPU handoff

**이번 실행의 GPU 사용 승인은 끝났다.** [최근 `start` 출력](../../../artifacts/sclab3/vqa-rank16-20261201/operator-events/20261201T022737.784865Z-start.log)은 패키지를 재사용했지만 일반 계정이 `gdm` 실행 파일을 확인하지 못해 `BLOCKED`였다. 이 출력만으로는 관리자 확인 파일이 발급되지 않았는지, 기한이 지났는지 구별할 수 없다. `start`를 다시 실행하기 전에 아래 블록으로 이미 배정된 L40S minor 1의 현재 그래픽 프로세스를 확인한다. 재배정이나 재전송이 아니다.

**SCLAB3에 이미 열어 둔 신뢰된 관리자 Bash**에서 아래 블록을 한 번 실행한다. GPU를 고르거나 화면을 판독하거나 PID를 입력할 필요가 없다. 지정한 한 장의 실시간 `nvidia-smi` 출력은 권한을 내린 시스템 Python으로 읽는다. 조건이 맞지 않거나 `/proc`의 실행 파일 신원을 확인할 수 없으면 새 확인 파일을 쓰지 않는다. 업로드된 파일을 root로 실행하거나 학습 계정의 권한을 바꾸지 않는다.

```bash
(
  set -euo pipefail
  export PATH=/usr/sbin:/usr/bin:/sbin:/bin LC_ALL=C
  read -r node </proc/sys/kernel/hostname
  if [[ ${node%%.*} != user-G5500-V7 || $UID != 0 || $EUID != 0 ]]; then
    printf '%s\n' '이 블록은 SCLAB3 관리자 Bash 전용입니다.' >&2
    exit 1
  fi
  uuid=GPU-7576b72d-45ba-6626-5ca6-98d6a1601aef
  minor=1
  pid=$(
    cd /
    /usr/bin/nvidia-smi -q -x -i "$uuid" |
      /usr/bin/setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs \
      /usr/bin/env -i LC_ALL=C /usr/bin/python3 -ISB -c '
import os, re, sys
from xml.etree import ElementTree as ET
def within(text, limit):
    m = re.fullmatch(r"([0-9]+) MiB", text or "")
    return m is not None and int(m[1]) <= limit
if os.geteuid() == 0:
    sys.exit("Refusing to parse telemetry as root")
g, = ET.parse(sys.stdin.buffer).getroot().findall("gpu")
ps = g.find("processes")
if (g.findtext("uuid") != sys.argv[1] or g.findtext("minor_number") != sys.argv[2]
        or g.findtext("product_name") not in ("NVIDIA L40S", "L40S")
        or g.findtext("utilization/gpu_util") != "0 %" or not within(g.findtext("fb_memory_usage/used"), 64)
        or ps is None or (ps.text or "").strip() or len(ps) != 1):
    sys.exit("Unconfirmed device, utilization, memory or process list")
p = ps[0]
pid = p.findtext("pid", "")
if (p.tag != "process_info" or p.findtext("type") != "G" or p.findtext("process_name") != "/usr/bin/gnome-shell"
        or not within(p.findtext("used_memory"), 16) or not re.fullmatch("[1-9][0-9]*", pid)):
    sys.exit("Unconfirmed graphics context")
print(pid)
' "$uuid" "$minor"
  )
  [[ $uuid =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]]
  [[ $minor =~ ^[1-5]$ && $pid =~ ^[1-9][0-9]*$ ]]
  proc=/proc/$pid
  ticks() { sed 's/^.*) //' "$proc/stat" | cut -d' ' -f20; }
  start=$(ticks); [[ $start =~ ^[0-9]+$ ]]
  uid=$(stat -c %u "$proc"); test "$uid" = "$(id -u gdm)"
  if ! test "$proc/exe" -ef /usr/bin/gnome-shell; then
    # The documented signed Ubuntu pre-upgrade executable, not an arbitrary deleted file.
    test "$(readlink "$proc/exe")" = '/usr/bin/gnome-shell (deleted)'
    test "$(sha256sum "$proc/exe" | cut -d' ' -f1)" = eb386ccf4cf786e8400e0f769abd7882143a39b0bd1919b35d67756aa30a5d3d
  fi
  test "$start" = "$(ticks)" && test "$uid" = "$(stat -c %u "$proc")" || exit 1
  f=$(mktemp /run/.vqa-rank16-allocation.XXXXXX)
  trap 'rm -f -- "$f"' EXIT
  printf '%s %s %s %s %s %s %s %s %s\n' ours-vqa-rank16-66666-v1 user \
    "$(cat /proc/sys/kernel/random/boot_id)" "$uuid" "$minor" "$(cut -d' ' -f1 /proc/uptime)" \
    "$pid" "$uid" "$start" > "$f"
  chmod 0644 "$f"; mv -T -- "$f" /run/ours-vqa-rank16-66666-v1-allocation
  printf 'VQA_RANK16_GPU_VERIFIED: %s (minor %s)\n' "$uuid" "$minor"
)
```

`VQA_RANK16_GPU_VERIFIED`가 나오면 **로컬 프로젝트 루트**에서 즉시 `python3 scripts/sclab3/vqa_rank16/operator_cli.py start`를 실행한다. 패키지는 재사용되며, 학습은 일반 `user`로만 동작한다. 확인 파일은 15분간 이번 부팅·UUID·minor·프로세스 신원에만 유효하다. 실행기는 GPU 상태·새 연산 프로세스·디스크·RAM·중복 실행 여부를 별도로 검사한다. 확인 성공 자체는 학습 시작이 아니다.

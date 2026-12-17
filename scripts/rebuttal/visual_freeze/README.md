# C1: fold-local CW visual freeze (operator only)

**Prepared, not launched.** Do not interrupt 1A. This is a separate research attempt under `results/visual_freeze/`, not a rebuttal completion gate. It neither replaces 1B nor changes `publish.py` or the serial 1B / Task 2 procedures. Use only the ordinary SCLAB3 `user` account for later execution. No remote command below is a workstation preparation step to run automatically.

## 1. Inspect now; no GPU, SSH or allocation

From the workstation checkout:

```bash
python3 -B scripts/rebuttal/visual_freeze/run.py plan
# Optional: verify the sealed scientific scripts and print exact per-fold native profiles.
A=artifacts/sclab3/xattn-o-comp/payload
"$A/python/bin/python3.10" -B scripts/rebuttal/visual_freeze/run.py plan --assets "$A"
```

C1 and the verified historical L40S Q/V+O arm use seed 6666, LR 0.001, rank 8/alpha 16, the same native populations, eight stages, and both original policies. Start every CW from the sealed pretrained base, train the visual block **and** LoRA over all five groups, then require exact fold-local parity of the bank and top-1 outputs with historical CW. From TN through CH, expand the Q/V+O LoRA factors warm while retaining one frozen CW visual block. Never load control weights to initialize C1, never reuse 1A's Q/V bank, and never compare folds across attempts.

## 2. After 1A **verifies**: recover locally, then stage only

Follow the [1A runbook](../warm_comp/README.md) through full server verification, copy into a fresh workstation receive directory, and retain all evidence including every checkpoint. Do not stage an estimated finish time, log, old GPU receipt or aggregate-only copy as completion. C1 admission depends on verified recovery, **not on 1A's scores**.

From the local repository root in the **operator's** Bash terminal:

```bash
set -euo pipefail; umask 077
read -r -p 'Fully recovered 1A attempt ID: ' WARM_ID
ID=c1-$(date -u +%Y%m%dT%H%M%SZ); HOST=user@165.132.172.62
CODE=scripts/rebuttal/visual_freeze; A=artifacts/sclab3/xattn-o-comp
"$A/payload/python/bin/python3.10" -B "$CODE/run.py" recover-1a --attempt "$ID" --after-1a "$WARM_ID"
REC=results/visual_freeze-preparation/$ID/recovery.json
SHA=$(sha256sum "$REC" | cut -d' ' -f1)
# Transfer only code, the pinned public control report, and the full-recovery receipt, not model/data.
tar -cf - "$CODE"/*.py "$A/results-report.json" "$REC" | ssh -T \
  -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none "$HOST" \
  "set -eu; umask 077; cd /data/midori; mkdir c1-code-$ID; tar --keep-old-files -xf - -C c1-code-$ID"
printf 'export ID=%q SHA=%q\n' "$ID" "$SHA"
```

`recover-1a` invokes the pinned full 1A verifier on the receiving workstation. Only if all five recomputed certificates, bank/trace/log hashes, summaries and CSV agree does it write the C1-attempt-specific receipt. Copy the **printed local digest**, not one derived on the server, into the next step. Staging creates an exclusive private directory; it does not start any workers or reserve a GPU.

## 3. Decide C1-first or 1B-first using live **combined** bounds

In the ordinary SCLAB3 Bash session, after pasting the `export` line:

```bash
set -euo pipefail; umask 077; cd /data/midori
: "${ID:?paste the local export}" "${SHA:?paste the verified local recovery digest}"
D=$PWD/c1-code-$ID; ENTRY=$D/scripts/rebuttal/visual_freeze/run.py
A=$PWD/ours-xattn-o-comp-6666-v1/payload; PY=$A/python/bin/python3.10
REC=$D/results/visual_freeze-preparation/$ID/recovery.json
CTRL=$D/artifacts/sclab3/xattn-o-comp/results-report.json
df -B1 /data/midori; grep -E '^(MemAvailable|MemTotal):' /proc/meminfo
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv; nvidia-smi
```

Use five explicitly **assigned**, distinct, currently idle L40S UUIDs, never minor numbers, historical UUIDs, L40 or a spare sixth worker. Budget the **whole batch** before choosing this order:

| Component | Policy (binary GiB) |
|---|---|
| Retained serial 1B outputs | 5 × 8 = 40; forty full weights alone cost about 36 **GB** |
| 1B temporary high-water allowance | At least 8 more (one full serial-fold allowance); increase for local scratch/checkpoint behavior |
| Untouched free-space floor | 17 beyond both experiments' outputs/scratch |
| C1 peak | 5 × (retained per fold + transient per fold), **at least 5 × (3 + 3)**. Sealed historical manifest `fold_budget=3221225472` is a conservative donor allowance, not a measured C1 peak. Include all eight stage saves plus final, router/checkpoint state, predictions, phase logs, materialization, temporaries, caches and possible coexisting files. The 52.9% final expert-parameter reduction is not a disk bound. |
| Host RAM | `MemAvailable` ≥ 5 × 48 + 8 = **248 GiB**; do not use MemTotal as free RAM |

This implementation's floor is **95 GiB free on `/data` before reserving**, not a claim that science consumes exactly that amount. An estimated 59 GB after 1A cannot pass. If there is no defensible whole-attempt bound, insufficient room/RAM, no assignment, or another campaign needs the resources, **do not launch C1 first**. Return to [serial 1B](../er_comp/README.md). Local recovery does not free server space. No permission to delete, move or truncate prior outputs is implied. Do not run 1B or Task 2 alongside C1.

Record the actual reviewed upper bounds in a new `budget.json` in the C1 code directory. The integer fields are GiB; `basis` is a nonempty string describing the source of the bounds (e.g., audited eight-stage historical and recovered 1A allocated sizes including caches, extra traces and simultaneous temporary-save margin). If a bound exceeds a floor, use the **larger** value. Example **schema only**, not capacity evidence:

```json
{"er_transient_gib": 8, "c1_retained_gib_per_fold": 3, "c1_transient_gib_per_fold": 3, "basis": ""}
```

An empty basis is rejected. Inspect this estimate without performing any admission or writes:

```bash
"$PY" -B "$ENTRY" plan --budget "$D/budget.json"
```

## 4. Explicit operator launch (only if admitted)

Use a persistent foreground operator terminal. Keep the fold order G0, G1, G2, G3, G4 when entering the assigned **full UUIDs**:

```bash
read -r -a GPUS -p 'Five assigned GPU UUIDs, G0..G4, space separated: '
"$PY" -B "$ENTRY" launch --attempt "$ID" --recovery "$REC" --recovery-sha256 "$SHA" \
  --control-report "$CTRL" --budget "$D/budget.json" --gpu-uuids "${GPUS[@]}"
```

The controller checks the same 1A identity and fold certificates on the server and authenticates the historical CW checkpoint/training/summary for each fold against the pinned report. These historical files are read-only comparators. It refuses a pre-existing attempt, takes a batch lock and per-UUID cooperative locks across C1 attempts and checks the native device mapping, zero utilization, ≤64 MiB, no compute contexts and allowlisted graphics. It holds an **allocated, unnamed ext4 file** of the entire future ER retained + transient budget while C1 runs. `df` therefore drops deliberately on admission; the reservation is released on last close, including ordinary failure. This is not a RAM reservation, GPU lease, filesystem quota or protection against other users' uncoordinated writes. Independently coordinate the five devices and host resources for the whole batch. Never delete a lock to force admission.

After materializing and verifying the exact native model/data/source per fold, the launcher checks *all* five devices, aggregate RAM and remaining disk **again**, before starting a single worker. It writes per-device, per-fold `admission.json` and `launch-admission.json`. Watch server-side `results/visual_freeze/$ID/G*/{train,validate,test}.log`. A PID, log entry or first optimizer step is not completion. Each fold is a separate one-rank native process per phase; training and both evaluation policies share one fold's banks. Any nonzero phase, missing exit receipt, missing checkpoint, CW mismatch or changed frozen visual is a non-result. Keep partial output; there is no overwrite, restart, automatic retry or mixing successful folds from failed attempts. If a new attempt is authorized, use a new ID and new local recovery receipt. No service, SSH launcher, privileged training or job killing is provided.

**Only a display-identity permission denial:** if an explicitly assigned idle device's sole rejection is `graphics_unverified` / `proc_exe_permission_denied`, an administrator may issue a ≤1-hour, attempt-specific receipt **before launch**. In the administrator's separate trusted session, independently check the five assigned devices, use a trusted root-only path for the standalone issuer, compare its pinned SHA before executing, and substitute only the campaign name. Do not run uploaded code as root. Reject other failure reasons; do not copy any +O, 1A, or other attempt's receipt.

```bash
set -euo pipefail; umask 077
read -r -p 'Exact C1 attempt ID: ' ID; [[ $ID =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]]
read -r -a GPUS -p 'Independently assigned idle UUID(s) needing display receipt: '
T=$(mktemp -d /run/c1-display-XXXXXXXX)
cp -- /data/midori/ours-xattn-o-comp-6666-v1/payload/scripts/sclab3/xattn_o_comp/allocation.py "$T/original.py"
printf '%s  %s\n' 002329b4cebbb38d663b67541388d15d178aeced97f286b2e16e937bdc04dd9e "$T/original.py" | sha256sum -c -
sed "s/^CAMPAIGN = 'ours-xattn-o-comp-6666-v1'$/CAMPAIGN = 'c1-visual-freeze-$ID'/" "$T/original.py" > "$T/allocation.py"
diff -u "$T/original.py" "$T/allocation.py" || test "$?" = 1  # review exactly the literal
grep -Fx "CAMPAIGN = 'c1-visual-freeze-$ID'" "$T/allocation.py"
/usr/bin/python3 -I "$T/allocation.py" "${GPUS[@]}"
```

Each permitted PID/UID/start-time must still match its UUID and boot. Live preflight is authoritative even with a receipt. If the original refusal occurred before any attempt directory was created, the same staged ID can be used; otherwise preserve it and stage a fresh one.

## 5. Collect and certify locally

Only after all five train/validate/test exit receipts exist and the controller reports `PHASES_COMPLETE`, return the **complete evidence and bank files** to a fresh local directory; do not modify server originals. The only exclusions below are disposable private copies/links, caches and scratch. From the original workstation checkout:

```bash
set -euo pipefail; : "${ID:?exact staged C1 ID}"; HOST=user@165.132.172.62
REL=results/visual_freeze/$ID; mkdir -p "$(dirname "$REL")"; mkdir "$REL"
rsync -a --exclude='cache/' --exclude='tmp/' --exclude='runtime-cache/' --exclude='scratch-*/' --exclude='**/inputs/native/' \
  -e 'ssh -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none' \
  "$HOST:/data/midori/$REL/" "$REL/"
PY=artifacts/sclab3/xattn-o-comp/payload/python/bin/python3.10
"$PY" -B scripts/rebuttal/visual_freeze/report.py "$REL"
"$PY" -B scripts/rebuttal/visual_freeze/report.py "$REL" --verify
```

`comparison.json` is the paired result; phase completion alone is not. Primary: final native top-1 absolute Novel and Seen AP₇ deltas in percentage points, C1 minus historical +O on matched questions and folds, equal fold weights. First applicable rule: (1) Seen < −1.00, major Seen loss; (2) Novel ≥ +0.50, ≥4/5 positive Novel folds and Seen ≥ −0.50, recovery; (3) Novel ≥ +0.50 and Seen < −0.50, trade-off; (4) Novel ≤ −0.50, Novel decline; (5) otherwise, recovery not demonstrated. Calibrated results, AP₆ and descriptive per-task analyses cannot override the primary. Do not schedule C2 by looking at these test results or infer that a null result identifies a sole mechanism. Resume the existing 1B → Task 2 sequence separately; its gates remain unchanged.

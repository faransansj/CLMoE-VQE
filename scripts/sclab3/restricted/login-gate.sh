#!/bin/dash
# sshd invokes the account's login shell with this exact forced command.
if [ "$#" = 2 ] && [ "$1" = -c ] && [ "$2" = scot-status-gate ]; then
    case "${SSH_ORIGINAL_COMMAND-}" in
        storage-report)
            if [ -r /var/lib/scot-native-control/storage-report.py ]; then
                exec /usr/bin/env -i PATH=/usr/sbin:/usr/bin:/sbin:/bin LC_ALL=C /usr/bin/sudo -n -u user -- /usr/bin/python3 -ISB /var/lib/scot-native-control/storage-report.py
            fi ;;
        status|logs|'logs G'[0-4]|'start-fold G'[0-4])
            exec /usr/bin/env -i PATH=/usr/sbin:/usr/bin:/sbin:/bin LC_ALL=C /usr/bin/sudo -n -- /var/lib/scot-native-control/control.py "$SSH_ORIGINAL_COMMAND" ;;
    esac
fi
printf '%s\n' 'DENIED: use status, logs, logs G0..G4, start-fold G0..G4, or the enabled storage-report' >&2
exit 1

#!/bin/bash
# Start or stop a SparkMan launcher through a throwaway login (created here, removed on exit; password never printed).
#   sm-launcher.sh start|stop LAUNCHER_ID
set -uo pipefail
ACT=$1; ID=$2; U=tmp-ergo-$$; SP=${SCRATCH:-/tmp/claude-0/sm-$$}; mkdir -p $SP; J=$SP/cj-$$
cleanup() { (cd /projects/SparkMan && pnpm -s user:remove $U >/dev/null 2>&1); rm -f $J; }
trap cleanup EXIT
P=$(openssl rand -hex 16)
(cd /projects/SparkMan && echo "$P" | pnpm -s user:set $U >/dev/null) || { echo "user:set failed"; exit 1; }
curl -s -c $J -H 'content-type: application/json' -d "{\"username\":\"$U\",\"password\":\"$P\"}" http://127.0.0.1:4100/api/auth/login | grep -q '"user"' || { echo "login failed"; exit 1; }
echo "$(date '+%F %T') $ACT $ID: $(curl -s -b $J -H 'content-type: application/json' -d '{}' -X POST http://127.0.0.1:4100/api/fleet/launchers/$ID/$ACT | head -c 400)"

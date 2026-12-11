#!/usr/bin/env bash
# SparkMan launcher entry (head spark-max): HawkBearPig/dgpp @b3a0f997 serving an Ergo EXL3 pack at TP4 on fabsw1.
# Runs as user, no sudo. Deployment JSON and extra engine flags come from current.json / current.knobs beside this
# script, so one launcher covers every mode (drafts on, --no-dflash plain, other packs).
# Resident weight images off: spark-max and spark-dell2 have no disk for a ~100 GiB image per rank.
set -euo pipefail
H=/home/user/ergo-dgpp
export DGPP_ENV_FILE=$H/site.env DGPP_RESIDENT_CACHE=off
cd $H/dgpp
knobs=$(cat $H/current.knobs 2>/dev/null || true)
exec python3 scripts/dgpp-cluster up --config $H/current.json --replace --ready-timeout 3300 ${knobs:+--knobs "$knobs"}

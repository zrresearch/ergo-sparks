#!/usr/bin/env bash
# SparkMan launcher stop: drain rank 0, stop every rank of the recorded deployment, collect peer logs.
set -uo pipefail
H=/home/user/ergo-dgpp
export DGPP_ENV_FILE=$H/site.env
cd $H/dgpp && python3 scripts/dgpp-cluster down --config $H/current.json

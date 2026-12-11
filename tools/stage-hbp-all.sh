#!/bin/bash
# HBP 3.08 pack + its english-code DSpark drafter onto all 4 Dells: library -> spark-dell1 (checked against SHA256SUMS),
# then spark-dell1 -> spark-max, spark-dell3, spark-dell2 over the fabric (checked again on each).
set -uo pipefail
T=~/research/ergo-sparks/tools
P=models--HawkBearPig--Ergo-EXL3-3.08bpw; PV=b17ff20d8ebc2f3f33dbbe61ac1c51f726e3d62e
Q=models--HawkBearPig--Ergo-dspark-EXL3-4bit-english-code; QV=9fc9ead0bbf81ace6b3ec776227f7c939b8bc494
$T/stage-pack.sh Amazon/hub/$Q $QV spark-dell1
out=$($T/stage-pack.sh Amazon/hub/$P $PV spark-dell1); echo "$out"; grep -q "STAGE OK" <<<"$out" || { echo "STAGE-ALL FAILED at dell1"; exit 1; }
$T/fanout-pack.sh $Q $QV 10.0.9.10 10.0.9.12 10.0.9.13
$T/fanout-pack.sh $P $PV 10.0.9.10 10.0.9.12 10.0.9.13
echo "STAGE-ALL DONE $(date +%H:%M:%S)"

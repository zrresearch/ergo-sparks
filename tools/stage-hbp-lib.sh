#!/bin/bash
# HBP 3.08 pack + english-code drafter from the library straight to one node (for nodes spark-dell1 cannot ssh to).
set -uo pipefail
T=~/research/ergo-sparks/tools; h=$1
$T/stage-pack.sh Amazon/hub/models--HawkBearPig--Ergo-dspark-EXL3-4bit-english-code 9fc9ead0bbf81ace6b3ec776227f7c939b8bc494 $h
$T/stage-pack.sh Amazon/hub/models--HawkBearPig--Ergo-EXL3-3.08bpw b17ff20d8ebc2f3f33dbbe61ac1c51f726e3d62e $h
